// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U43b: `approx` at f64 (`Div`, `Sqrt`, `Rsqrt`, `Recip`, `Exp2`, `Log2`) checks, plans by the same rule, runs in the
//! oracle as the exact function, and is bounded by `approx_within_f64`.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{ApproxSpelling, Numerics, QualOp, RoundMode, ScalarExpr, UnaryOp};
use unpopped::kernel::{BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::numerics_f64::{LOG2_ABS_FLOOR_F64, approx_within_f64};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::types::TypeError;
use unpopped_vocab::ElementKind::F64;

fn approx() -> Numerics {
    Numerics {
        approx: true,
        ..Numerics::default()
    }
}

fn kernel(value: ScalarExpr) -> KernelFn {
    KernelFn::new(
        "qapprox",
        F64,
        vec![Param::buffer("out", F64, BufferRole::Write, Some(1))],
        vec![],
        unpopped::kernel::Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn unary(op: UnaryOp, x: f64) -> ScalarExpr {
    ScalarExpr::Unary(op, Box::new(ScalarExpr::Const(x)))
}

fn run(k: &KernelFn) -> f64 {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[0.0]))];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()[0]
}

fn refusal(value: ScalarExpr) -> Option<&'static str> {
    match check_kernel(&kernel(value)) {
        Err(KernelError::Type(TypeError::IllegalQualifier { why })) => Some(why),
        _ => None,
    }
}

#[test]
fn each_f64_approx_operation_checks_and_runs_as_the_exact_function() {
    // operands whose f32 results differ from the f64 ones, so a narrowing oracle fails
    let x = 3.0 + 2f64.powi(-40);
    let div = ScalarExpr::Div(
        Box::new(ScalarExpr::Const(1.0)),
        Box::new(ScalarExpr::Const(x)),
    );
    for (value, want) in [
        (div, 1.0 / x),
        (unary(UnaryOp::Sqrt, x), x.sqrt()),
        (unary(UnaryOp::Rsqrt, x), 1.0 / x.sqrt()),
        (unary(UnaryOp::Recip, x), 1.0 / x),
        (unary(UnaryOp::Exp2, x), x.exp2()),
        (unary(UnaryOp::Log2, x), x.log2()),
    ] {
        let k = kernel(ScalarExpr::Qualified(Box::new(value.clone()), approx()));
        check_kernel(&k).unwrap_or_else(|e| panic!("{value:?}: {e:?}"));
        assert_eq!(run(&k).to_bits(), want.to_bits(), "{value:?}");
    }
}

#[test]
fn the_f64_approx_refusals_name_their_reason() {
    let q = |v: ScalarExpr, n| ScalarExpr::Qualified(Box::new(v), n);
    let why = refusal(q(unary(UnaryOp::Cos, 0.5), approx())).expect("cos");
    assert!(why.contains("no f64 ulp bound"), "{why}");
    let directed = Numerics {
        round: RoundMode::TowardZero,
        ..approx()
    };
    let why = refusal(q(unary(UnaryOp::Sqrt, 2.0), directed)).expect("directed");
    assert!(why.contains("rounding direction"), "{why}");
    let hinted = Numerics {
        spelling: Some(ApproxSpelling::Expf),
        ..approx()
    };
    assert!(refusal(q(unary(UnaryOp::Exp2, 2.0), hinted)).is_some());
    let flush = Numerics {
        ftz: true,
        ..approx()
    };
    let why = refusal(q(unary(UnaryOp::Recip, 2.0), flush)).expect("ftz");
    assert!(why.contains("ftz"), "{why}");
    // without approx, a reciprocal at f64 is still not a qualifiable node
    let toward = Numerics {
        round: RoundMode::TowardZero,
        ..Numerics::default()
    };
    assert!(refusal(q(unary(UnaryOp::Recip, 2.0), toward)).is_some());
}

#[test]
fn the_f64_bound_is_four_ulps_and_can_fail() {
    let exact = 1.5f64;
    let ulps = |n: u64| f64::from_bits(exact.to_bits() + n);
    assert!(approx_within_f64(QualOp::Div, exact, exact));
    assert!(approx_within_f64(QualOp::Div, ulps(4), exact));
    assert!(!approx_within_f64(QualOp::Div, ulps(5), exact));
    // an f32-precision answer is far outside
    assert!(!approx_within_f64(
        QualOp::Recip,
        f64::from(1.0f32 / 3.0),
        1.0 / 3.0
    ));
    assert!(!approx_within_f64(QualOp::Sqrt, f64::NAN, exact));
    // Log2's floor holds near a zero result, for Log2 only
    let tiny = 2f64.powi(-60);
    assert!(approx_within_f64(
        QualOp::Log2,
        tiny + LOG2_ABS_FLOOR_F64 / 2.0,
        tiny
    ));
    assert!(!approx_within_f64(
        QualOp::Exp2,
        tiny + LOG2_ABS_FLOOR_F64 / 2.0,
        tiny
    ));
}
