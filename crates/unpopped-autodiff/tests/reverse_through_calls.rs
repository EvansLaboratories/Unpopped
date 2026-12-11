// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped_autodiff::reverse_module` must be the transpose of `forward_module`: for any seed `s` and direction `v`,
//! `s . forward(v) == reverse(s) . v`. Forward mode through calls is checked against central differences elsewhere.

use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{
    Block, BufferRole, CallArg, GroupKind, KernelFn, LocalDecl, LocalGroup, Module, Param, Place,
    Stmt, StructField,
};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_autodiff::{AutodiffError, forward_module, reverse_module};
use unpopped_vocab::ElementKind as K;

const X: [f64; 2] = [0.8, 1.7];
const DIRECTION: [f64; 2] = [0.7, -1.3];
const SEED: [f64; 2] = [1.3, -0.6];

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

fn set(local: u32, value: E) -> Stmt {
    Stmt::Assign { local, value }
}

fn call(callee: u32, (a, b): (E, E), result: u32) -> Stmt {
    Stmt::Call {
        callee,
        args: vec![CallArg::Scalar(a), CallArg::Scalar(b)],
        result: Some(result),
    }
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

fn buffers(values: [&[f64; 2]; 4]) -> Vec<KernelArg> {
    values
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f64(&[2], *v)))
        .collect()
}

fn values(arg: &KernelArg) -> Vec<f64> {
    match arg {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Run a reverse kernel, under a one-thread launch if it has allocations.
fn run(k: &KernelFn, args: &mut [KernelArg]) {
    if k.allocs.is_empty() {
        run_kernel(k, args).expect("runs");
    } else {
        let launched = k
            .clone()
            .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        run_launch(&launched, args).expect("runs");
    }
}

/// `m` is an entry over `x[2]` and `y[2]` that stores both elements of `y`.
fn check(m: &Module) {
    let pushed = {
        let d = forward_module(m, 0, &[0, 1]).expect("forward");
        let mut args = buffers([&X, &[0.0; 2], &DIRECTION, &[0.0; 2]]);
        run_module(&d, 0, &mut args).expect("forward runs");
        values(&args[3])
    };
    let d = reverse_module(m, 0, &[0, 1]).expect("reverse");
    let mut args = buffers([&X, &[0.0; 2], &[0.0; 2], &SEED]);
    run(&d, &mut args);
    let want = dot(&SEED, &pushed);
    let got = dot(&values(&args[2]), &DIRECTION);
    assert!(want != 0.0, "the case does not discriminate");
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} against {want}"
    );
    assert_eq!(values(&args[3]), [0.0, 0.0], "both seeds are consumed");
}

#[test]
fn a_callee_inlined_twice_keeps_its_two_activations_apart() {
    let caller = entry(
        2,
        vec![
            call(1, (local(0), local(1)), 2),
            call(1, (local(2), local(0)), 3),
            store(1, 0, local(2)),
            store(1, 1, local(3)),
        ],
    );
    check(&Module::new(vec![caller, product()]));
}

#[test]
fn a_tuple_call_and_a_call_that_takes_only_the_first_value() {
    let tuple = Stmt::CallTuple {
        callee: 1,
        args: vec![CallArg::Scalar(local(0)), CallArg::Scalar(local(1))],
        results: vec![2, 3],
    };
    let caller = entry(
        3,
        vec![
            tuple,
            call(1, (local(3), local(2)), 4),
            store(1, 0, local(4)),
            store(1, 1, local(3)),
        ],
    );
    check(&Module::new(vec![caller, pair()]));
}

/// The middle function calls `product` between two assignments of a local of its own.
#[test]
fn a_callee_that_calls_another() {
    let middle = two_argument(
        3,
        vec![
            let_(2, local(0)),
            set(2, mul(local(2), local(2))),
            call(2, (local(2), local(1)), 3),
            set(2, mul(local(2), local(3))),
            let_(4, local(2)),
        ],
    )
    .with_result(4);
    let caller = entry(
        1,
        vec![
            call(1, (local(0), local(1)), 2),
            store(1, 0, local(2)),
            store(1, 1, mul(local(0), local(2))),
        ],
    );
    check(&Module::new(vec![caller, middle, product()]));
}

/// `to[0] = sin(from[0]) * s; to[1] = from[1] * from[1]`, with the buffers in the opposite order to the caller's.
fn writes() -> KernelFn {
    KernelFn::new(
        "writes",
        K::F64,
        vec![
            Param::buffer("to", K::F64, BufferRole::Write, Some(1)),
            Param::scalar("s", K::F64, 0),
            Param::buffer("from", K::F64, BufferRole::Read, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64); 3],
        Block(vec![
            load(1, 2, 0),
            load(2, 2, 1),
            store(0, 0, mul(sin(local(1)), local(0))),
            store(0, 1, mul(local(2), local(2))),
        ]),
    )
}

#[test]
fn buffers_passed_to_a_callee() {
    let pass = Stmt::Call {
        callee: 1,
        args: vec![
            CallArg::Buffer(1),
            CallArg::Scalar(local(1)),
            CallArg::Buffer(0),
        ],
        result: None,
    };
    check(&Module::new(vec![entry(0, vec![pass]), writes()]));
}

/// The same through a function in between, which holds the two buffers in yet another order.
#[test]
fn buffers_passed_through_a_function_in_between() {
    let outer = |callee, buffers: [u32; 2]| Stmt::Call {
        callee,
        args: vec![
            CallArg::Buffer(buffers[0]),
            CallArg::Scalar(local(0)),
            CallArg::Buffer(buffers[1]),
        ],
        result: None,
    };
    let between = KernelFn::new(
        "between",
        K::F64,
        vec![
            Param::buffer("from", K::F64, BufferRole::Read, Some(1)),
            Param::scalar("s", K::F64, 0),
            Param::buffer("to", K::F64, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(K::F64)],
        Block(vec![outer(2, [2, 0])]),
    );
    let mut caller = entry(0, vec![]);
    caller.body.0.push(Stmt::Call {
        callee: 1,
        args: vec![
            CallArg::Buffer(0),
            CallArg::Scalar(local(1)),
            CallArg::Buffer(1),
        ],
        result: None,
    });
    check(&Module::new(vec![caller, between, writes()]));
}

#[test]
fn struct_and_group_arguments() {
    let callee = KernelFn::new(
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
    .with_result(2);
    let pass = |arg, result| Stmt::Call {
        callee: 1,
        args: vec![arg],
        result: Some(result),
    };
    let caller = entry(
        2,
        vec![
            pass(CallArg::Struct(vec![sin(local(0)), local(1)]), 2),
            pass(CallArg::Group(0), 3),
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
    check(&Module::new(vec![caller, callee]));
}

/// A loop in the caller around a call of a function that has a branch and a loop of its own.
#[test]
fn a_call_inside_a_loop_of_a_callee_with_a_branch_and_a_loop() {
    let count = |local, end, body| Stmt::For {
        local,
        start: E::ConstInt(0, K::I32),
        end: E::ConstInt(end, K::I32),
        step: E::ConstInt(1, K::I32),
        unroll: Default::default(),
        body: Block(body),
    };
    let greater = E::Binary(BinaryOp::CmpGt, Box::new(local(0)), Box::new(E::Const(1.0)));
    let mut callee = two_argument(
        1,
        vec![
            let_(2, local(0)),
            Stmt::If {
                cond: greater,
                then: Block(vec![set(2, sin(local(2)))]),
                els: Block(vec![set(2, mul(local(2), local(2)))]),
            },
            count(3, 2, vec![set(2, add(mul(local(2), local(1)), local(0)))]),
        ],
    )
    .with_result(2);
    callee.locals.push(LocalDecl::scalar(K::I32));
    let pass = vec![call(1, (local(0), local(1)), 2), set(0, local(2))];
    let mut caller = entry(
        1,
        vec![
            count(3, 3, pass),
            store(1, 0, local(0)),
            store(1, 1, mul(local(0), local(1))),
        ],
    );
    caller.locals.push(LocalDecl::scalar(K::I32));
    check(&Module::new(vec![caller, callee]));
}

fn refusal(m: &Module) -> String {
    match reverse_module(m, 0, &[0, 1]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

/// A module whose entry calls function 1, `callee`, once.
fn calling(callee: KernelFn) -> Module {
    let caller = entry(
        0,
        vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Scalar(local(0)), CallArg::Scalar(local(1))],
            result: None,
        }],
    );
    Module::new(vec![caller, callee])
}

#[test]
fn what_cannot_be_inlined_is_refused() {
    let returns = two_argument(0, vec![Stmt::Return]);
    assert!(refusal(&calling(returns)).contains("Return"));
    let recursive = two_argument(0, vec![]).with_max_depth(2);
    assert_eq!(refusal(&calling(recursive)), "a recursive function");
    let mut single = two_argument(0, vec![]);
    single.compute = K::F32;
    assert!(matches!(
        reverse_module(&calling(single), 0, &[0, 1]),
        Err(AutodiffError::MixedFloat(what)) if what == "function 1"
    ));
}

/// Eleven functions, each calling the next one twice: 2046 calls once inlined.
#[test]
fn calls_that_double_at_every_level_are_refused() {
    let twice = |next| {
        let pass = Stmt::Call {
            callee: next,
            args: vec![CallArg::Scalar(local(0)), CallArg::Scalar(local(1))],
            result: None,
        };
        two_argument(0, vec![pass.clone(), pass])
    };
    let mut fns = calling(twice(2)).fns;
    fns.extend((3..12).map(twice));
    fns.push(two_argument(0, vec![]));
    assert!(refusal(&Module::new(fns)).contains("inlined calls"));
}
