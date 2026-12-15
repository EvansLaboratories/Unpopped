// SPDX-License-Identifier: MIT OR Apache-2.0
//! `DimExpr::ceil_div`, `floor_mod`, `min` and `max`: built from the existing nodes, checked against integer arithmetic.

use unpopped_vocab::shape_expr::{
    DimExpr, DimValue, Extent, ShapeDecline, decode_dim, encode_dim, eval_dim,
};

fn run(e: &DimExpr) -> Result<DimValue, ShapeDecline> {
    eval_dim(e, &[], &[])
}

const SMALL: [i64; 9] = [-7, -4, -3, -1, 1, 2, 3, 4, 7];
const EXTENTS: [i64; 6] = [0, 1, 2, 7, 1 << 40, i64::MAX];

#[test]
fn ceil_div_and_floor_mod_match_the_mathematical_quotient() {
    let c = DimExpr::Const;
    for a in (-13..=13).chain([1 << 40, i64::MAX]) {
        for b in SMALL {
            let (wa, wb) = (i128::from(a), i128::from(b));
            let floor = wa.div_euclid(wb) - i128::from(wb < 0 && wa.rem_euclid(wb) != 0);
            let ceil = floor + i128::from(floor * wb != wa);
            let of = |v: i128| Ok(DimValue::Known(i64::try_from(v).expect("in range")));
            if i64::try_from(ceil).is_ok() && i64::try_from(floor * wb).is_ok() {
                assert_eq!(run(&DimExpr::ceil_div(c(a), c(b))), of(ceil), "{a} {b}");
                let rem = run(&DimExpr::floor_mod(c(a), c(b)));
                assert_eq!(rem, of(wa - floor * wb), "{a} {b}");
            }
        }
    }
}

#[test]
fn min_is_the_smaller_extent() {
    for a in EXTENTS {
        for b in EXTENTS {
            if (a, b) != (i64::MAX, 0) {
                let e = DimExpr::min(DimExpr::Const(a), DimExpr::Const(b));
                assert_eq!(run(&e), Ok(DimValue::Known(a.min(b))), "{a} {b}");
            }
        }
    }
}

#[test]
fn max_is_the_larger_extent() {
    for a in EXTENTS {
        for b in EXTENTS {
            if (a, b) != (i64::MAX, 0) {
                let e = DimExpr::max(DimExpr::Const(a), DimExpr::Const(b));
                assert_eq!(run(&e), Ok(DimValue::Known(a.max(b))), "{a} {b}");
                assert_eq!(decode_dim(&encode_dim(&e)), Ok(e));
            }
        }
    }
    let p = DimExpr::max(DimExpr::Param(0), DimExpr::Const(4));
    assert_eq!(eval_dim(&p, &[], &[Extent::Symbolic]), Ok(DimValue::Gap));
}

#[test]
fn they_decline_as_div_does_surface_a_gap_and_encode_with_no_new_tag() {
    let c = DimExpr::Const;
    for e in [
        DimExpr::ceil_div(c(1), c(0)),
        DimExpr::floor_mod(c(1), c(0)),
    ] {
        assert_eq!(run(&e), Err(ShapeDecline::DivByZero));
    }
    for e in [
        DimExpr::ceil_div(c(i64::MIN), c(-1)),
        DimExpr::floor_mod(c(i64::MIN), c(-1)),
    ] {
        assert_eq!(run(&e), Err(ShapeDecline::DivOverflow));
    }
    let p = DimExpr::min(DimExpr::Param(0), c(4));
    assert_eq!(eval_dim(&p, &[], &[Extent::Symbolic]), Ok(DimValue::Gap));
    let e = DimExpr::ceil_div(DimExpr::Param(0), c(8));
    assert_eq!(decode_dim(&encode_dim(&e)), Ok(e));
}
