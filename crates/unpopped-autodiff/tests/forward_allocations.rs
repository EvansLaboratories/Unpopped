// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff` computes through allocations and sum reductions must match a central difference of
//! the original, both run by the oracle.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, CollectiveKind, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::{run_launch, run_launch_module};
use unpopped_autodiff::{AutodiffError, forward, forward_module};
use unpopped_vocab::ElementKind as K;

const STEP: f64 = 1e-6;
const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];

fn index(i: u32) -> E {
    E::ConstInt(i128::from(i), K::U32)
}

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index(i)],
    }
}

fn cell(alloc: u32, i: u32) -> Place {
    Place::Alloc {
        alloc,
        index: index(i),
    }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place, value: E) -> Stmt {
    Stmt::Store { place, value }
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn sin(a: E) -> E {
    E::Unary(UnaryOp::Sin, Box::new(a))
}

fn array(space: MemorySpace) -> AllocDecl {
    AllocDecl::new("a", space, K::F64, Extent::Static(2))
}

/// A kernel over `x[2]` and `y[2]` with the allocation `a`, whose body loads `x` into locals 0 and 1 first.
fn kernel(a: AllocDecl, rest: Vec<Stmt>) -> KernelFn {
    let mut body = vec![load(0, at(0, 0)), load(1, at(0, 1))];
    body.extend(rest);
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 4],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![a])
}

/// `y[0] = a[0]` and `y[1] = a[1]`, through locals 2 and 3.
fn copy_out() -> Vec<Stmt> {
    vec![
        load(2, cell(0, 0)),
        load(3, cell(0, 1)),
        store(at(1, 0), local(2)),
        store(at(1, 1), local(3)),
    ]
}

/// The buffers after `run` has been given `buffers`.
fn after(buffers: &[&[f64]], run: impl FnOnce(&mut [KernelArg])) -> Vec<Vec<f64>> {
    let mut args: Vec<_> = buffers
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[v.len() as i64], v)))
        .collect();
    run(&mut args);
    args.iter()
        .map(|a| match a {
            KernelArg::Buffer(b) => b.to_f64_vec(),
            other => panic!("not a buffer: {other:?}"),
        })
        .collect()
}

/// `primal` and `derivative` run a kernel over `x, y` and its derivative over `x, y, dx, dy`.
fn compare(primal: impl Fn(&mut [KernelArg]), derivative: impl Fn(&mut [KernelArg])) {
    let moved = |s: f64| [X[0] + s * DIRECTION[0], X[1] + s * DIRECTION[1]];
    let value = |x: [f64; 2]| after(&[&x, &[0.0; 2]], &primal)[1].clone();
    let (up, down) = (value(moved(STEP)), value(moved(-STEP)));
    let got = after(&[&X, &[0.0; 2], &DIRECTION, &[0.0; 2]], derivative);
    assert_eq!(got[1], value(X), "primal");
    for i in 0..2 {
        let difference = (up[i] - down[i]) / (2.0 * STEP);
        assert!(
            (got[3][i] - difference).abs() <= 1e-5 * difference.abs().max(1.0),
            "output {i}: tangent {}, difference {difference}",
            got[3][i]
        );
    }
}

fn check_module_tangent(m: &Module) {
    let d = forward_module(m, 0, &[0, 1]).expect("differentiable");
    compare(
        |args| run_launch_module(m, 0, args).expect("runs"),
        |args| run_launch_module(&d, 0, args).expect("the derivative runs"),
    );
}

#[test]
fn a_value_keeps_its_tangent_through_a_private_array() {
    let mut body = vec![
        store(cell(0, 0), sin(local(0))),
        store(cell(0, 1), mul(local(0), local(1))),
    ];
    body.extend(copy_out());
    check_module_tangent(&Module::new(vec![kernel(
        array(MemorySpace::Private),
        body,
    )]));
}

#[test]
fn an_initial_value_that_is_never_overwritten_has_a_zero_tangent() {
    let bits = |v: f64| i128::from(v.to_bits());
    let table = array(MemorySpace::Private).with_init(vec![bits(3.0), bits(5.0)]);
    // Only the first cell is overwritten; the second stays 5.
    let mut body = vec![store(cell(0, 0), mul(local(0), local(1)))];
    body.extend(copy_out());
    check_module_tangent(&Module::new(vec![kernel(table, body)]));
}

#[test]
fn a_constant_table_scales_the_tangent() {
    let bits = |v: f64| i128::from(v.to_bits());
    let table = array(MemorySpace::Constant).with_init(vec![bits(3.0), bits(5.0)]);
    let body = vec![
        load(2, cell(0, 0)),
        load(3, cell(0, 1)),
        store(at(1, 0), mul(local(0), local(2))),
        store(at(1, 1), mul(local(1), local(3))),
    ];
    check_module_tangent(&Module::new(vec![kernel(table, body)]));
}

/// `to[0] = sin(a)` and `to[1] = a * a`.
fn writer() -> KernelFn {
    KernelFn::new(
        "writer",
        K::F64,
        vec![
            Param::scalar("a", K::F64, 0),
            Param::buffer("to", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64)],
        Block(vec![
            store(at(1, 0), sin(local(0))),
            store(at(1, 1), mul(local(0), local(0))),
        ]),
    )
}

#[test]
fn a_callee_writes_the_tangent_of_an_array_it_is_passed() {
    let mut body = vec![Stmt::Call {
        callee: 1,
        args: vec![CallArg::Scalar(local(1)), CallArg::Alloc(0)],
        result: None,
    }];
    body.extend(copy_out());
    let caller = kernel(array(MemorySpace::Private), body);
    check_module_tangent(&Module::new(vec![caller, writer()]));
}

/// Two threads: thread `i` puts `sin(x[i]) * x[i]` in shared memory, and every thread writes the block's sum to `y`.
fn summing(op: ReduceOp) -> KernelFn {
    let me = || E::Exec(ExecId::ThreadIdx(0));
    let mine = |buffer| Place::Logical {
        buffer,
        coords: vec![me()],
    };
    let shared = || Place::Alloc {
        alloc: 0,
        index: me(),
    };
    KernelFn::new(
        "sum",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![
            load(0, mine(0)),
            store(shared(), mul(sin(local(0)), local(0))),
            load(1, shared()),
            Stmt::Collective {
                kind: CollectiveKind::Reduce(op),
                value: local(1),
                result: 2,
                scope: Scope::Block,
            },
            store(mine(1), local(2)),
        ]),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]))
    .with_allocs(vec![array(MemorySpace::Shared)])
}

#[test]
fn the_tangent_of_a_sum_reduction_is_the_sum_of_the_tangents() {
    let k = summing(ReduceOp::Sum);
    let d = forward(&k, &[0, 1]).expect("differentiable");
    compare(
        |args| run_launch(&k, args).expect("runs"),
        |args| run_launch(&d, args).expect("the derivative runs"),
    );
}

/// The product reduction goes through a `Shared` array as the sum does.
#[test]
fn the_tangent_of_a_product_reduction_through_an_array_matches_a_difference() {
    let k = summing(ReduceOp::Prod);
    let d = forward(&k, &[0, 1]).expect("differentiable");
    compare(
        |args| run_launch(&k, args).expect("runs"),
        |args| run_launch(&d, args).expect("the derivative runs"),
    );
}

#[test]
fn an_array_of_a_float_type_with_no_tangent_is_refused() {
    let narrow = AllocDecl::new("a", MemorySpace::Private, K::Fp8E5M2, Extent::Static(2));
    assert!(matches!(
        forward(&kernel(narrow, Vec::new()), &[0]),
        Err(AutodiffError::MixedFloat(what)) if what == "allocation 0"
    ));
}
