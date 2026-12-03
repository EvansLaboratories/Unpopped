// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Rounding at F16 and BF16** (ROADMAP U43b): `numerics_f64::eval_qualified_half` against the independent Python exact-rational
//! reference (`tools/gen_half_directed_vectors.py`, rows in `tests/data/numerics_half_directed.txt`).

use unpopped::ir::{Numerics, QualOp, RoundMode};
use unpopped::numerics_f64::eval_qualified_half;
use unpopped_vocab::ElementKind;

const DATA: &str = include_str!("data/numerics_half_directed.txt");

/// `(mantissa bits, exponent bits)`.
fn layout(ty: ElementKind) -> (u32, u32) {
    if ty == ElementKind::F16 {
        (10, 5)
    } else {
        (7, 8)
    }
}

fn decode(ty: ElementKind, w: u16) -> f64 {
    let (m, e) = layout(ty);
    let exp = i32::from(w >> m) & ((1 << e) - 1);
    let frac = i32::from(w) & ((1 << m) - 1);
    let bias = (1 << (e - 1)) - 1;
    let sig = if exp == 0 { frac } else { frac | (1 << m) };
    let mag = f64::from(sig) * 2f64.powi(exp.max(1) - bias - m as i32);
    let mag = if exp == (1 << e) - 1 {
        f64::INFINITY
    } else {
        mag
    };
    if w & 0x8000 != 0 { -mag } else { mag }
}

#[test]
fn every_row_matches_the_independent_reference() {
    let mut rows = 0;
    let mut bad = Vec::new();
    for line in DATA.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let ty = match f[0] {
            "f16" => ElementKind::F16,
            "bf16" => ElementKind::Bf16,
            other => panic!("unknown type {other}"),
        };
        let op = match f[1] {
            "add" => QualOp::Add,
            "sub" => QualOp::Sub,
            "mul" => QualOp::Mul,
            "div" => QualOp::Div,
            "fma" => QualOp::Fma,
            "sqrt" => QualOp::Sqrt,
            other => panic!("unknown op {other}"),
        };
        let round = match f[2] {
            "rn" => RoundMode::NearestEven,
            "rz" => RoundMode::TowardZero,
            "rd" => RoundMode::TowardNegInf,
            "ru" => RoundMode::TowardPosInf,
            other => panic!("unknown mode {other}"),
        };
        let words: Vec<u16> = f[3..]
            .iter()
            .map(|w| u16::from_str_radix(w, 16).expect("a hex word"))
            .collect();
        let args: Vec<f64> = words[..op.arity()].iter().map(|&w| decode(ty, w)).collect();
        let n = Numerics {
            round,
            ..Numerics::default()
        };
        let got = eval_qualified_half(ty, op, n, &args);
        // bits, so the sign of a zero counts
        if got.to_bits() != decode(ty, words[3]).to_bits() {
            bad.push(format!("{line} got {got:e}"));
        }
        rows += 1;
    }
    assert_eq!(rows, 2 * 6 * 4 * 40);
    assert!(
        bad.is_empty(),
        "{} rows differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(5)]
    );
}
