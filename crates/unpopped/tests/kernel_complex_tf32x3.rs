// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Complex 3xTF32 GEMM at the kernel layer** (CUTLASS survey row 26). The kernel is compared bit for bit with an independently
//! written reference that rounds to TF32 by scaling in `f64`, not by the kernel's bit arithmetic. A second check shows the
//! emulation is closer to the exact `f64` complex product than a plain TF32 product. Corpora: values whose low mantissa bits
//! matter (with ties), a NaN, and all-negative operands.

use unpopped::kernel::check_kernel;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;

#[path = "support/complex_tf32x3.rs"]
mod fixture;
use fixture::{F32, K, M, Mutant, N, complex_tf32x3_gemm};

type Z = (f32, f32);

fn buf(v: &[f32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        F32,
        vec![v.len() as i64],
        vec![1],
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ))
}

fn run(mutant: Mutant, a: &[Z], b: &[Z]) -> Vec<f32> {
    let k = complex_tf32x3_gemm(mutant);
    assert_eq!(check_kernel(&k), Ok(()));
    let flat = |z: &[Z]| -> Vec<f32> { z.iter().flat_map(|&(re, im)| [re, im]).collect() };
    let mut args = vec![buf(&flat(a)), buf(&flat(b)), buf(&[0.0; M * N * 2])];
    run_launch(&k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(o) = &args[2] else {
        unreachable!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn same(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
}

/// Round to TF32, ties away from zero, by exact scaling in `f64`.
fn tf32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let wide = f64::from(x);
    let quantum = f64::powi(2.0, wide.abs().log2().floor() as i32 - 10);
    ((wide / quantum).round() * quantum) as f32
}

fn split(x: f32) -> (f32, f32) {
    let hi = tf32(x);
    (hi, tf32(x - hi))
}

/// `acc` plus (or minus) the three terms of `x * y`, one rounding per term.
fn three(mut acc: f32, x: f32, y: f32, sign: f32) -> f32 {
    let ((xh, xl), (yh, yl)) = (split(x), split(y));
    for p in [xh * yh, xh * yl, xl * yh] {
        acc += sign * p;
    }
    acc
}

fn reference(a: &[Z], b: &[Z]) -> Vec<f32> {
    let mut out = Vec::new();
    for m in 0..M {
        for n in 0..N {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for k in 0..K {
                let (x, y) = (a[m * K + k], b[k * N + n]);
                re = three(three(re, x.0, y.0, 1.0), x.1, y.1, -1.0);
                im = three(three(im, x.0, y.1, 1.0), x.1, y.0, 1.0);
            }
            out.extend([re, im]);
        }
    }
    out
}

fn exact(a: &[Z], b: &[Z]) -> Vec<f64> {
    let wide = |z: Z| (f64::from(z.0), f64::from(z.1));
    let mut out = Vec::new();
    for m in 0..M {
        for n in 0..N {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for k in 0..K {
                let (x, y) = (wide(a[m * K + k]), wide(b[k * N + n]));
                re += x.0 * y.0 - x.1 * y.1;
                im += x.0 * y.1 + x.1 * y.0;
            }
            out.extend([re, im]);
        }
    }
    out
}

/// Parts `+-(s + j * 2^-13 + 2^-23)`: tf32 drops bits from every one, and some heads need the rounding.
fn corpus() -> (Vec<Z>, Vec<Z>) {
    let part = |i: usize, step: usize| {
        let j = (i * step + 3) % 16;
        let v = 1.0 + (i % 3) as f32 + j as f32 * f32::powi(2.0, -13) + f32::powi(2.0, -22);
        if (i * step) % 5 < 2 { -v } else { v }
    };
    let a = (0..M * K).map(|i| (part(i, 5), part(i, 3))).collect();
    let b = (0..K * N).map(|i| (part(i, 7), part(i, 11))).collect();
    (a, b)
}

fn corpus_nan() -> (Vec<Z>, Vec<Z>) {
    let (mut a, b) = corpus();
    a[K + 1].1 = f32::NAN;
    (a, b)
}

fn corpus_negative() -> (Vec<Z>, Vec<Z>) {
    let (a, b) = corpus();
    let neg = |v: Vec<Z>| v.iter().map(|z| (-z.0.abs(), -z.1.abs())).collect();
    (neg(a), neg(b))
}

#[test]
fn the_kernel_matches_the_reference_on_every_corpus() {
    for (name, (a, b)) in [
        ("ordinary", corpus()),
        ("nan", corpus_nan()),
        ("negative", corpus_negative()),
    ] {
        let got = run(Mutant::None, &a, &b);
        let want = reference(&a, &b);
        assert!(same(&got, &want), "{name}: {got:?} vs {want:?}");
    }
    // the NaN reaches row 1 only
    let (a, b) = corpus_nan();
    let nan_rows: Vec<bool> = reference(&a, &b)
        .chunks(N * 2)
        .map(|row| row.iter().any(|x| x.is_nan()))
        .collect();
    assert_eq!(nan_rows, vec![false, true]);
}

#[test]
fn three_terms_are_closer_to_the_exact_product_than_plain_tf32() {
    let (a, b) = corpus();
    let want = exact(&a, &b);
    let error = |got: Vec<f32>| -> f64 {
        got.iter()
            .zip(&want)
            .map(|(&g, w)| (f64::from(g) - w).abs())
            .sum()
    };
    let (three, plain) = (
        error(run(Mutant::None, &a, &b)),
        error(run(Mutant::HiOnly, &a, &b)),
    );
    assert!(three * 20.0 < plain, "{three} vs {plain}");
}

#[test]
fn the_mutants_fail_by_value() {
    let (a, b) = corpus();
    let want = reference(&a, &b);
    for mutant in [
        Mutant::HiOnly,
        Mutant::OneCrossTerm,
        Mutant::Truncated,
        Mutant::ConjugateB,
    ] {
        let got = run(mutant, &a, &b);
        assert!(got.iter().all(|x| x.is_finite()), "{mutant:?}");
        assert!(!same(&got, &want), "{mutant:?} must differ");
    }
}
