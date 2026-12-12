// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through allocations must be the transpose of forward mode through them, both run by the oracle.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt, Unroll,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{forward, reverse, reverse_module};
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];
const SEED: [f64; 2] = [1.3, -0.6];

fn index(i: u32) -> E {
    E::ConstInt(i128::from(i), K::U32)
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

fn at(buffer: u32, i: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn cell(i: E) -> Place {
    Place::Alloc { alloc: 0, index: i }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place, value: E) -> Stmt {
    Stmt::Store { place, value }
}

fn array(space: MemorySpace) -> AllocDecl {
    AllocDecl::new("a", space, K::F64, Extent::Static(2))
}

/// A kernel over `x[2]` and `y[2]` with the allocation `a`; locals 0 and 1 hold `x`, 2 to 5 are free and local 6 is a
/// loop counter.
fn kernel(a: AllocDecl, rest: Vec<Stmt>) -> KernelFn {
    let mut body = vec![load(0, at(0, index(0))), load(1, at(0, index(1)))];
    body.extend(rest);
    let mut locals = vec![LocalDecl::scalar(K::F64); 6];
    locals.push(LocalDecl::scalar(K::U32));
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![a])
}

/// `y[i] = a[i]`, through locals 4 and 5.
fn copy_out() -> [Stmt; 4] {
    [
        load(4, cell(index(0))),
        load(5, cell(index(1))),
        store(at(1, index(0)), local(4)),
        store(at(1, index(1)), local(5)),
    ]
}

/// The buffers after `k` has been given `buffers`.
fn run(k: &KernelFn, buffers: &[[f64; 2]]) -> Vec<Vec<f64>> {
    let mut args: Vec<KernelArg> = buffers
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64_as(K::F64, &[2], v)))
        .collect();
    run_launch(k, &mut args).expect("runs");
    args.iter()
        .map(|a| match a {
            KernelArg::Buffer(b) => b.to_f64_vec(),
            other => panic!("not a buffer: {other:?}"),
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `SEED . forward(DIRECTION) == reverse(SEED) . DIRECTION`, for a kernel that stores both elements of `y`.
fn assert_transposes(name: &str, k: &KernelFn) {
    let zero = [0.0; 2];
    let pushed = run(
        &forward(k, &[0, 1]).expect("forward"),
        &[X, zero, DIRECTION, zero],
    );
    let want = dot(&SEED, &pushed[3]);
    let pulled = run(
        &reverse(k, &[0, 1]).expect("reverse"),
        &[X, zero, zero, SEED],
    );
    let got = dot(&pulled[2], &DIRECTION);
    assert!(want != 0.0, "{name}: the case does not discriminate");
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{name}: {got} against {want}"
    );
    assert_eq!(
        pulled[3], zero,
        "{name}: every stored element gives up its seed"
    );
}

fn assert_in_every_space(name: &str, body: &[Stmt]) {
    use MemorySpace::{Global, Private, Shared};
    for space in [Private, Shared, Global] {
        let k = kernel(array(space), body.to_vec());
        assert_transposes(&format!("{name}, {space:?}"), &k);
    }
}

#[test]
fn an_element_written_twice_keeps_each_values_adjoint_apart() {
    let mut body = vec![
        store(cell(index(0)), mul(local(0), local(0))),
        load(2, cell(index(0))),
        store(cell(index(0)), sin(local(2))),
        load(3, cell(index(0))),
        store(cell(index(1)), mul(local(3), local(1))),
    ];
    body.extend(copy_out());
    assert_in_every_space("twice", &body);
}

/// `for i in 0..2 { v = x[i]; a[i] = v * v; w = a[i]; a[i] = sin(w) * x0 }`.
#[test]
fn a_loop_indexes_the_allocation_by_its_counter() {
    let pass = vec![
        load(2, at(0, local(6))),
        store(cell(local(6)), mul(local(2), local(2))),
        load(3, cell(local(6))),
        store(cell(local(6)), mul(sin(local(3)), local(0))),
    ];
    let mut body = vec![Stmt::For {
        local: 6,
        start: index(0),
        end: index(2),
        step: index(1),
        unroll: Unroll::default(),
        body: Block(pass),
    }];
    body.extend(copy_out());
    assert_in_every_space("loop", &body);
}

/// The index of a store is a local that is assigned again afterwards.
#[test]
fn a_reassigned_index_is_put_back() {
    let one = Stmt::Assign {
        local: 6,
        value: index(1),
    };
    let mut body = vec![
        Stmt::Let {
            local: 6,
            init: index(0),
        },
        store(cell(local(6)), mul(local(0), local(1))),
        one,
        store(cell(local(6)), sin(local(1))),
    ];
    body.extend(copy_out());
    assert_in_every_space("index", &body);
}

#[test]
fn a_branch_writes_the_allocation() {
    let cond = E::Binary(BinaryOp::CmpLt, Box::new(local(0)), Box::new(local(1)));
    let mut body = vec![
        store(cell(index(0)), local(0)),
        store(cell(index(1)), local(1)),
        Stmt::If {
            cond,
            then: Block(vec![store(cell(index(0)), mul(local(1), sin(local(0))))]),
            els: Block(vec![]),
        },
    ];
    body.extend(copy_out());
    assert_in_every_space("branch", &body);
}

/// The values a table starts with have no gradient, and a `Constant` table needs no adjoint.
#[test]
fn tables_give_no_gradient_of_their_own() {
    let table = |space| {
        let mut a = array(space);
        a.init = Some(vec![
            i128::from(2.0_f64.to_bits()),
            i128::from(3.0_f64.to_bits()),
        ]);
        a
    };
    let body = vec![
        load(2, cell(index(0))),
        load(3, cell(index(1))),
        store(at(1, index(0)), mul(local(2), local(0))),
        store(at(1, index(1)), mul(local(3), local(1))),
    ];
    for space in [MemorySpace::Constant, MemorySpace::Private] {
        assert_transposes("table", &kernel(table(space), body.clone()));
    }
}

/// Two threads, each with its own element of the allocation: `y[t] = sin(a[t])` with `a[t] = x[t] * x[t]`.
#[test]
fn threads_with_their_own_elements_transpose() {
    let thread = || E::Exec(ExecId::ThreadIdx(0));
    let body = vec![
        load(0, at(0, thread())),
        store(cell(thread()), mul(local(0), local(0))),
        load(1, cell(thread())),
        store(at(1, thread()), sin(local(1))),
    ];
    for space in [MemorySpace::Shared, MemorySpace::Global] {
        let mut k = kernel(array(space), Vec::new());
        k.body = Block(body.clone());
        let k = k.with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
        assert_transposes(&format!("{space:?}"), &k);
    }
}

/// A call is inlined beside the entry's own allocation.
#[test]
fn the_entry_keeps_its_allocation_through_a_call() {
    let square = KernelFn::new(
        "square",
        K::F64,
        vec![Param::scalar("v", K::F64, 0)],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(vec![Stmt::Let {
            local: 1,
            init: mul(local(0), local(0)),
        }]),
    )
    .with_result(1);
    let mut body = vec![
        Stmt::Call {
            callee: 1,
            args: vec![CallArg::Scalar(local(0))],
            result: Some(2),
        },
        store(cell(index(0)), local(2)),
        store(cell(index(1)), local(1)),
    ];
    body.extend(copy_out());
    let m = Module::new(vec![kernel(array(MemorySpace::Private), body), square]);
    let d = reverse_module(&m, 0, &[0, 1]).expect("reverse");
    let zero = [0.0; 2];
    let pulled = run(&d, &[X, zero, zero, SEED]);
    assert_eq!(pulled[2], [2.0 * X[0] * SEED[0], SEED[1]]);
}
