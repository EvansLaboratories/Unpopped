// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through `Break`, `Continue` and `Return`. Forward mode leaves them as they are, so it is the other
//! side of each comparison, and the original kernel is the other side for the values.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, forward, reverse, reverse_bounded, reverse_module};
use unpopped_vocab::ElementKind as K;

const X: [f64; 3] = [0.4, 0.7, 0.9];
const DIRECTION: [f64; 3] = [0.3, -1.1, 0.8];
const SEED: [f64; 3] = [1.3, -0.6, 0.5];

fn local(i: u32) -> E {
    E::Local(i)
}

fn int(v: i128) -> E {
    E::ConstInt(v, K::U32)
}

fn real(v: f64) -> E {
    E::Const(v)
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn compare(op: BinaryOp, a: E, b: E) -> E {
    E::Binary(op, Box::new(a), Box::new(b))
}

fn above(a: E, b: E) -> E {
    compare(BinaryOp::CmpGt, a, b)
}

fn below(a: E, b: E) -> E {
    compare(BinaryOp::CmpLt, a, b)
}

fn set(local: u32, value: E) -> Stmt {
    Stmt::Assign { local, value }
}

fn when(cond: E, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(Vec::new()),
    }
}

fn count(local: u32, end: u32, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        local,
        start: int(0),
        end: int(end.into()),
        step: int(1),
        unroll: Default::default(),
        body: Block(body),
    }
}

fn repeat(cond: E, body: Vec<Stmt>) -> Stmt {
    Stmt::While {
        cond,
        body: Block(body),
    }
}

/// Thread `i` of three runs `body`, with `x = local 0` its input element and `v = local 1` starting there, and then
/// stores `v`. Locals 2 and up have the types in `more`.
fn threaded(more: &[K], body: Vec<Stmt>) -> KernelFn {
    let thread = E::Exec(ExecId::ThreadIdx(0));
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![thread.clone()],
    };
    let mut all = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Let {
            local: 1,
            init: local(0),
        },
    ];
    all.extend(body);
    all.push(Stmt::Store {
        place: at(1),
        value: local(1),
    });
    let types = [K::F64, K::F64].iter().chain(more);
    KernelFn::new(
        "entry",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        types.map(|&t| LocalDecl::scalar(t)).collect(),
        Block(all),
    )
    .with_launch(LaunchShape::new([3, 1, 1], [1, 1, 1]))
}

/// `v = v * (x + 0.5)`, and then `v = v + x * x` on the passes where that left it small.
fn continuing() -> KernelFn {
    let body = vec![
        set(1, mul(local(1), add(local(0), real(0.5)))),
        when(above(local(1), real(0.6)), vec![Stmt::Continue]),
        set(1, add(local(1), mul(local(0), local(0)))),
    ];
    threaded(&[K::U32], vec![count(2, 4, body)])
}

/// `v = v * v + x` until `v` passes 1.2, at most five times.
fn breaking() -> KernelFn {
    let body = vec![
        when(above(local(1), real(1.2)), vec![Stmt::Break]),
        set(1, add(mul(local(1), local(1)), local(0))),
    ];
    threaded(&[K::U32], vec![count(2, 5, body)])
}

fn widened() -> CastSpec {
    CastSpec {
        to: K::F64,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    }
}

/// A `While` left by a `Break` that stands before its counter's increment, and the counter read afterwards.
fn breaking_a_while() -> KernelFn {
    let body = vec![
        set(1, add(local(1), mul(local(0), local(0)))),
        when(above(local(1), real(1.5)), vec![Stmt::Break]),
        set(2, add(local(2), int(1))),
    ];
    let body = vec![
        Stmt::Let {
            local: 2,
            init: int(0),
        },
        repeat(below(local(2), int(6)), body),
        set(
            1,
            mul(
                local(1),
                add(local(0), E::Cast(Box::new(local(2)), widened())),
            ),
        ),
    ];
    threaded(&[K::U32], body)
}

/// Threads return from inside two loops, or run past them; each way stores its own function of `x`.
fn returning() -> KernelFn {
    let thread = E::Exec(ExecId::ThreadIdx(0));
    let leave = vec![
        Stmt::Store {
            place: Place::Logical {
                buffer: 1,
                coords: vec![thread],
            },
            value: mul(local(1), local(0)),
        },
        Stmt::Return,
    ];
    let inner = vec![
        when(above(local(1), real(1.0)), leave),
        set(1, add(mul(local(1), local(0)), local(0))),
    ];
    let outer = vec![count(3, 2, inner), set(1, mul(local(1), local(1)))];
    let body = vec![count(2, 2, outer), set(1, add(local(1), local(0)))];
    threaded(&[K::U32; 2], body)
}

/// A `Break` and a `Continue` in an inner loop that sits in an `If` in a `While` with a `Continue` of its own.
fn mixed() -> KernelFn {
    let inner = vec![
        set(1, add(local(1), local(0))),
        when(above(local(1), real(2.5)), vec![Stmt::Break]),
        when(above(local(1), real(1.5)), vec![Stmt::Continue]),
        set(1, mul(local(1), add(local(0), real(0.8)))),
    ];
    let pass = vec![
        set(2, add(local(2), int(1))),
        when(
            below(local(2), int(3)),
            vec![count(3, 3, inner), Stmt::Continue],
        ),
        set(1, mul(local(1), local(0))),
    ];
    let body = vec![
        Stmt::Let {
            local: 2,
            init: int(0),
        },
        repeat(below(local(2), int(4)), pass),
    ];
    threaded(&[K::U32; 2], body)
}

fn buffer(values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64_as(
        K::F64,
        &[values.len() as i64],
        values,
    ))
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

fn run(k: &KernelFn, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    run_launch(k, args).map(drop)
}

/// `d`, a reverse kernel of `k`, computes `k`'s values, and `s . forward(v) == reverse(s) . v`.
fn assert_transposes(k: &KernelFn, d: &KernelFn) {
    let zero = [0.0; 3];
    let mut original = [&X, &zero].map(|v| buffer(v));
    run(k, &mut original).expect("runs");
    let pushed = forward(k, &[0, 1]).expect("forward");
    let mut args = [&X, &zero, &DIRECTION, &zero].map(|v| buffer(v));
    run(&pushed, &mut args).expect("forward runs");
    let tangent = values(&args[3]);
    let mut args = [&X, &zero, &zero, &SEED].map(|v| buffer(v));
    run(d, &mut args).expect("reverse runs");
    assert_eq!(values(&args[1]), values(&original[1]), "the values");
    let (left_over, gradient) = (values(&args[3]), values(&args[2]));
    let used: Vec<f64> = SEED.iter().zip(&left_over).map(|(s, l)| s - l).collect();
    let (want, got) = (dot(&used, &tangent), dot(&gradient, &DIRECTION));
    assert!(want != 0.0, "the case does not discriminate");
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} against {want}"
    );
}

#[test]
fn a_for_with_continue_transposes() {
    let k = continuing();
    assert_transposes(&k, &reverse(&k, &[0, 1]).expect("reverse"));
}

#[test]
fn a_for_with_break_transposes() {
    let k = breaking();
    assert_transposes(&k, &reverse(&k, &[0, 1]).expect("reverse"));
}

#[test]
fn a_while_with_break_transposes() {
    let k = breaking_a_while();
    assert_transposes(&k, &reverse_bounded(&k, &[0, 1], 6).expect("reverse"));
}

#[test]
fn a_return_from_inside_loops_transposes() {
    let k = returning();
    assert_transposes(&k, &reverse(&k, &[0, 1]).expect("reverse"));
}

#[test]
fn nested_exits_transpose() {
    let k = mixed();
    assert_transposes(&k, &reverse_bounded(&k, &[0, 1], 4).expect("reverse"));
}

/// The bound of `reverse_bounded` counts the passes the original makes, however it leaves them.
#[test]
fn the_bound_still_traps_a_loop_with_a_break() {
    let k = breaking_a_while();
    let d = reverse_bounded(&k, &[0, 1], 1).expect("reverse");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &zero, &SEED].map(|v| buffer(v));
    assert_eq!(run(&d, &mut args), Err(KernelTrap::DeviceTrap));
}

/// `r = x`, or `x * x` where the function goes on past its `Return`.
fn returning_callee() -> KernelFn {
    KernelFn::new(
        "square_the_large",
        K::F64,
        vec![Param::scalar("x", K::F64, 0)],
        vec![LocalDecl::scalar(K::F64); 2],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: local(0),
            },
            when(below(local(0), real(0.5)), vec![Stmt::Return]),
            set(1, mul(local(1), local(0))),
        ]),
    )
    .with_result(1)
}

/// The callee is called on every pass of a loop, so what its `Return` set is cleared by the next call.
#[test]
fn a_return_in_a_called_function_transposes() {
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Scalar(local(1))],
        result: Some(3),
    };
    let pass = vec![call, set(1, add(local(3), local(0)))];
    let entry = threaded(&[K::U32, K::F64], vec![count(2, 3, pass)]);
    let m = Module::new(vec![entry.clone(), returning_callee()]);
    let d = reverse_module(&m, 0, &[0, 1]).expect("reverse");
    // The same computation without the call: the callee's two ways written out.
    let pass = vec![
        Stmt::Let {
            local: 3,
            init: local(1),
        },
        when(
            compare(BinaryOp::CmpGe, local(1), real(0.5)),
            vec![set(3, mul(local(3), local(1)))],
        ),
        set(1, add(local(3), local(0))),
    ];
    let flat = threaded(&[K::U32, K::F64], vec![count(2, 3, pass)]);
    assert_transposes(&flat, &d);
}

/// A `Bool` has no constant to be declared with outside its branch.
#[test]
fn a_bool_declared_in_a_branch_is_refused_by_name() {
    let mask = Place::Logical {
        buffer: 2,
        coords: vec![int(0)],
    };
    let mut k = threaded(
        &[K::Bool],
        vec![when(
            above(local(1), real(0.5)),
            vec![Stmt::Load {
                local: 2,
                place: mask,
            }],
        )],
    );
    k.params
        .push(Param::buffer("m", K::Bool, BufferRole::Read, Some(1)));
    assert!(matches!(
        reverse(&k, &[0, 1]),
        Err(AutodiffError::Unsupported(what)) if what.contains("Bool")
    ));
}

/// A `Trap` that no thread reaches is kept where it is; one that a thread reaches ends the launch.
#[test]
fn a_trap_is_kept() {
    let past = |limit| {
        let body = vec![
            set(1, mul(local(1), local(0))),
            when(above(local(1), real(limit)), vec![Stmt::Trap]),
        ];
        threaded(&[], body)
    };
    let k = past(10.0);
    assert_transposes(&k, &reverse(&k, &[0, 1]).expect("reverse"));
    let d = reverse(&past(0.5), &[0, 1]).expect("reverse");
    let zero = [0.0; 3];
    let mut args = [&X, &zero, &zero, &SEED].map(|v| buffer(v));
    assert_eq!(run(&d, &mut args), Err(KernelTrap::DeviceTrap));
}
