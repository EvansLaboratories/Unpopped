// SPDX-License-Identifier: MIT OR Apache-2.0
//! An approximate cosine's bound is reported as unknown: the vendor states the error of `__cosf` as an absolute figure, not
//! in ulps.

use unpopped::contract::{AccuracyKey, ulp_bound};
use unpopped::ir::{Numerics, ScalarExpr, UnaryOp, input};
use unpopped_vocab::ArchSku;

fn key() -> AccuracyKey {
    AccuracyKey::for_target(ArchSku::Sm89.into())
}

fn unary(op: UnaryOp) -> ScalarExpr {
    ScalarExpr::Unary(op, Box::new(input(0).0))
}

fn approx(e: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Qualified(
        Box::new(e),
        Numerics {
            approx: true,
            ..Numerics::default()
        },
    )
}

#[test]
fn an_approximate_cosine_has_no_finite_bound() {
    assert!(ulp_bound(&approx(unary(UnaryOp::Cos)), &key()).is_infinite());
}

#[test]
fn an_approximate_tangent_has_no_finite_bound() {
    assert!(ulp_bound(&approx(unary(UnaryOp::Tan)), &key()).is_infinite());
    // the control: the exact tangent has one
    assert!(ulp_bound(&unary(UnaryOp::Tan), &key()).is_finite());
}

#[test]
fn an_approximate_sine_has_no_finite_bound() {
    assert!(ulp_bound(&approx(unary(UnaryOp::Sin)), &key()).is_infinite());
    let nested = ScalarExpr::Add(
        Box::new(unary(UnaryOp::Exp)),
        Box::new(approx(unary(UnaryOp::Sin))),
    );
    assert!(ulp_bound(&nested, &key()).is_infinite());
}

#[test]
fn it_stays_unknown_inside_a_larger_body() {
    let body = ScalarExpr::Add(
        Box::new(unary(UnaryOp::Exp)),
        Box::new(ScalarExpr::Mul(
            Box::new(approx(unary(UnaryOp::Cos))),
            Box::new(input(0).0),
        )),
    );
    assert!(ulp_bound(&body, &key()).is_infinite());
}

/// Controls: the plain cosine and the other approximate forms keep their finite ratings, so the change removes one figure only.
#[test]
fn the_plain_cosine_and_other_approximate_forms_are_unchanged() {
    assert_eq!(ulp_bound(&unary(UnaryOp::Cos), &key()), 2.0);
    let exp2 = ulp_bound(&approx(unary(UnaryOp::Exp2)), &key());
    assert!(
        exp2.is_finite() && exp2 > 2.0,
        "approximate exp2 stays rated: {exp2}"
    );
    let sin = ulp_bound(&unary(UnaryOp::Sin), &key());
    assert_eq!(sin, 2.0);
}
