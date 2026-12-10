// SPDX-License-Identifier: MIT OR Apache-2.0
//! The tangent `unpopped_autodiff::forward_module` computes through calls must match a central difference of the
//! original module, both run by the oracle.

use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, GroupKind, KernelFn, LocalDecl, LocalGroup, Module, Param, Place,
    Stmt, StructField,
};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_autodiff::{AutodiffError, forward_module};
use unpopped_vocab::ElementKind as K;

const STEP: f64 = 1e-6;

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::ConstInt(i128::from(i), K::U32)],
    }
}

fn local(i: u32) -> E {
    E::Local(i)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn sin(a: E) -> E {
    E::Unary(UnaryOp::Sin, Box::new(a))
}

fn load(local: u32, buffer: u32, i: u32) -> Stmt {
    Stmt::Load {
        local,
        place: at(buffer, i),
    }
}

fn store(buffer: u32, i: u32, value: E) -> Stmt {
    Stmt::Store {
        place: at(buffer, i),
        value,
    }
}

fn let_(local: u32, init: E) -> Stmt {
    Stmt::Let { local, init }
}

fn scalars(a: E, b: E) -> Vec<CallArg> {
    vec![CallArg::Scalar(a), CallArg::Scalar(b)]
}

/// A callee of two `F64` parameters (locals 0 and 1) with `more` further `F64` locals.
fn two_argument(more: usize, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        "callee",
        K::F64,
        vec![Param::scalar("a", K::F64, 0), Param::scalar("b", K::F64, 1)],
        vec![LocalDecl::scalar(K::F64); 2 + more],
        Block(body),
    )
}

/// `sin(a) * b`.
fn product() -> KernelFn {
    two_argument(1, vec![let_(2, mul(sin(local(0)), local(1)))]).with_result(2)
}

/// `(a * b, a + sin(b))`.
fn pair() -> KernelFn {
    two_argument(
        2,
        vec![
            let_(2, mul(local(0), local(1))),
            let_(3, add(local(0), sin(local(1)))),
        ],
    )
    .with_result(2)
    .with_results([3])
}

/// The entry: loads `x[0]` and `x[1]` into locals 0 and 1, runs `rest`, with `more` further `F64` locals.
fn entry(more: usize, rest: Vec<Stmt>) -> KernelFn {
    let mut body = vec![load(0, 0, 0), load(1, 0, 1)];
    body.extend(rest);
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 2 + more],
        Block(body),
    )
}

/// Run `m` on `x` (and `direction`, for a derivative module): the contents of every buffer afterwards.
fn run(m: &Module, buffers: &[&[f64]]) -> Vec<Vec<f64>> {
    let mut args: Vec<_> = buffers
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[v.len() as i64], v)))
        .collect();
    run_module(m, 0, &mut args).expect("the module runs");
    args.iter()
        .map(|a| match a {
            KernelArg::Buffer(b) => b.to_f64_vec(),
            other => panic!("not a buffer: {other:?}"),
        })
        .collect()
}

/// Every output of `m`, an entry over `x[2]` and `y[2]`, must keep its value and have the central difference as its
/// tangent.
fn check(m: &Module) {
    let d = forward_module(m, 0, &[0, 1]).expect("differentiable");
    let x = [0.8, 1.7];
    let direction = [0.7, -1.3];
    let moved = |s: f64| [x[0] + s * direction[0], x[1] + s * direction[1]];
    let value = |x: [f64; 2]| run(m, &[&x, &[0.0; 2]])[1].clone();
    let (up, down) = (value(moved(STEP)), value(moved(-STEP)));
    let got = run(&d, &[&x, &[0.0; 2], &direction, &[0.0; 2]]);
    assert_eq!(got[1], value(x), "primal");
    for i in 0..2 {
        let difference = (up[i] - down[i]) / (2.0 * STEP);
        assert!(
            (got[3][i] - difference).abs() <= 1e-5 * difference.abs().max(1.0),
            "output {i}: tangent {}, difference {difference}",
            got[3][i]
        );
    }
}

#[test]
fn a_call_with_a_result_and_a_second_call_that_reuses_it() {
    let call = |args, result| Stmt::Call {
        callee: 1,
        args,
        result: Some(result),
    };
    let caller = entry(
        2,
        vec![
            call(scalars(local(0), local(1)), 2),
            call(scalars(local(2), local(0)), 3),
            store(1, 0, local(2)),
            store(1, 1, local(3)),
        ],
    );
    check(&Module::new(vec![caller, product()]));
}

#[test]
fn a_tuple_call() {
    let caller = entry(
        2,
        vec![
            Stmt::CallTuple {
                callee: 1,
                args: scalars(local(0), local(1)),
                results: vec![2, 3],
            },
            store(1, 0, local(2)),
            store(1, 1, local(3)),
        ],
    );
    check(&Module::new(vec![caller, pair()]));
}

/// A `Call` of a function that returns two values takes the first; the derivative still has to name all of them.
#[test]
fn a_call_that_takes_only_the_first_of_two_values() {
    let caller = entry(
        1,
        vec![
            Stmt::Call {
                callee: 1,
                args: scalars(local(0), local(1)),
                result: Some(2),
            },
            store(1, 0, local(2)),
            store(1, 1, local(0)),
        ],
    );
    check(&Module::new(vec![caller, pair()]));
}

#[test]
fn a_callee_that_calls_another() {
    let middle = two_argument(
        1,
        vec![Stmt::Call {
            callee: 2,
            args: scalars(mul(local(0), local(0)), local(1)),
            result: Some(2),
        }],
    )
    .with_result(2);
    let caller = entry(
        1,
        vec![
            Stmt::Call {
                callee: 1,
                args: scalars(local(0), local(1)),
                result: Some(2),
            },
            store(1, 0, local(2)),
            store(1, 1, local(1)),
        ],
    );
    check(&Module::new(vec![caller, middle, product()]));
}

/// `to[0] = sin(from[0]) * s; to[1] = from[1] * from[1]`.
fn buffer_callee() -> KernelFn {
    KernelFn::new(
        "writes",
        K::F64,
        vec![
            Param::buffer("from", K::F64, BufferRole::Read, Some(1)),
            Param::scalar("s", K::F64, 0),
            Param::buffer("to", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![
            load(1, 0, 0),
            load(2, 0, 1),
            store(2, 0, mul(sin(local(1)), local(0))),
            store(2, 1, mul(local(2), local(2))),
        ]),
    )
}

fn calls_with_buffers() -> Module {
    let caller = entry(
        0,
        vec![Stmt::Call {
            callee: 1,
            args: vec![
                CallArg::Buffer(0),
                CallArg::Scalar(local(1)),
                CallArg::Buffer(1),
            ],
            result: None,
        }],
    );
    Module::new(vec![caller, buffer_callee()])
}

#[test]
fn buffers_passed_to_a_callee() {
    check(&calls_with_buffers());
}

/// With `x` not differentiated, the callee reads no tangent of it: only the scalar's tangent, here zero, remains.
#[test]
fn a_buffer_that_is_not_differentiated_passed_to_a_callee() {
    let d = forward_module(&calls_with_buffers(), 0, &[1]).expect("differentiable");
    let got = run(&d, &[&[0.8, 1.7], &[0.0; 2], &[9.0; 2]]);
    assert_eq!(got[2], [0.0, 0.0]);
    assert_eq!(d.fns[1].params.len(), 5, "from, s, to, d_s, d_to");
}

/// `p.a * p.b`, with `p` a struct parameter.
fn struct_callee() -> KernelFn {
    KernelFn::new(
        "fields",
        K::F64,
        vec![Param::structure(
            "p",
            vec![
                StructField::new("a", K::F64, 0),
                StructField::new("b", K::F64, 1),
            ],
        )],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![let_(2, mul(local(0), local(1)))]),
    )
    .with_result(2)
}

#[test]
fn struct_and_group_arguments() {
    let call = |args, result| Stmt::Call {
        callee: 1,
        args: vec![args],
        result: Some(result),
    };
    let fields = CallArg::Struct(vec![sin(local(0)), local(1)]);
    let caller = entry(
        2,
        vec![
            call(fields, 2),
            call(CallArg::Group(0), 3),
            store(1, 0, local(2)),
            store(1, 1, local(3)),
        ],
    )
    .with_group(LocalGroup::new(
        "g",
        GroupKind::Struct {
            field_names: vec!["a".into(), "b".into()],
        },
        vec![1, 0],
    ));
    check(&Module::new(vec![caller, struct_callee()]));
}

#[test]
fn recursion_is_refused() {
    let again = two_argument(
        0,
        vec![Stmt::If {
            cond: E::ConstInt(0, K::U32),
            then: Block(vec![Stmt::Call {
                callee: 1,
                args: scalars(local(0), local(1)),
                result: None,
            }]),
            els: Block(Vec::new()),
        }],
    )
    .with_max_depth(2);
    let caller = entry(
        0,
        vec![Stmt::Call {
            callee: 1,
            args: scalars(local(0), local(1)),
            result: None,
        }],
    );
    assert!(matches!(
        forward_module(&Module::new(vec![caller, again]), 0, &[0]),
        Err(AutodiffError::Unsupported(what)) if what == "a recursive function"
    ));
}

#[test]
fn a_floating_point_allocation_passed_to_a_callee_is_refused() {
    let reads = KernelFn::new(
        "reads",
        K::F64,
        vec![Param::buffer("from", K::F64, BufferRole::Read, Some(1))],
        vec![LocalDecl::scalar(K::F64)],
        Block(vec![load(0, 0, 0)]),
    );
    let caller = entry(
        0,
        vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Alloc(0)],
            result: None,
        }],
    )
    .with_allocs(vec![AllocDecl::new(
        "a",
        MemorySpace::Private,
        K::F64,
        Extent::Static(1),
    )]);
    assert!(matches!(
        forward_module(&Module::new(vec![caller, reads]), 0, &[0]),
        Err(AutodiffError::Unsupported(what)) if what.contains("allocation")
    ));
}
