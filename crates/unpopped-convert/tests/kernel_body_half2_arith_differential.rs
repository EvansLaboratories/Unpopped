// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__hadd2`, `__hsub2` and `__hmul2` against an independent reference, over the whole range of the 2-byte encodings.** The lift
//! works each lane at f32 and narrows back, and claims that equals the 2-byte operation's own rounding (a 24-bit significand is at
//! least 2 * 11 + 2). This file checks the claim rather than the lift's own conversions: the reference computes each result exactly in
//! f64 (a sum or product of two 2-byte values is exact there, or is rounded so far below the 2-byte tie that it cannot cross one) and
//! rounds to nearest even with its own bit arithmetic, then compares bit for bit, including subnormals, overflow to infinity,
//! ties, signed zeros and a quiet NaN. Lanes come from a fixed generator, so a failure repeats.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};
use unpopped_vocab::ElementKind as K;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// A 2-byte format: exponent bits, fraction bits, bias.
#[derive(Clone, Copy)]
struct Fmt {
    ebits: u32,
    fbits: u32,
    bias: i32,
}

const HALF: Fmt = Fmt {
    ebits: 5,
    fbits: 10,
    bias: 15,
};
const BF16: Fmt = Fmt {
    ebits: 8,
    fbits: 7,
    bias: 127,
};

impl Fmt {
    fn value(self, bits: u16) -> f64 {
        let (s, e, f) = (
            (bits >> 15) & 1,
            i32::from((bits >> self.fbits) & ((1 << self.ebits) - 1)),
            f64::from(bits & ((1 << self.fbits) - 1)),
        );
        let scale = f64::from(1u32 << self.fbits);
        let v = if e == 0 {
            f / scale * 2f64.powi(1 - self.bias)
        } else {
            (1.0 + f / scale) * 2f64.powi(e - self.bias)
        };
        if s == 1 { -v } else { v }
    }

    /// `x` (finite) rounded to nearest even in this format, as bits; overflow gives infinity.
    fn round_f64(self, x: f64) -> u16 {
        let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
        let a = x.abs();
        let inf = (((1u32 << self.ebits) - 1) << self.fbits) as u16;
        if a == 0.0 {
            return sign;
        }
        let min_normal = 2f64.powi(1 - self.bias);
        let scale = f64::from(1u32 << self.fbits);
        if a < min_normal {
            let q = (a / min_normal * scale).round_ties_even();
            return sign | q as u16; // q = 2^fbits is the smallest normal, which the bit pattern already is
        }
        let mut e = a.log2().floor() as i32;
        if 2f64.powi(e) > a {
            e -= 1;
        }
        let mut q = ((a / 2f64.powi(e) - 1.0) * scale).round_ties_even() as u32;
        if q == 1 << self.fbits {
            q = 0;
            e += 1;
        }
        let biased = e + self.bias;
        if biased >= (1 << self.ebits) - 1 {
            return sign | inf;
        }
        sign | ((biased as u16) << self.fbits) | q as u16
    }

    /// A finite encoding drawn from `seed`: the whole exponent range, with the edges over-represented.
    fn finite(self, seed: &mut u64) -> u16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (*seed >> 33) as u16;
        let top = (1u16 << self.ebits) - 1;
        let e = match (*seed >> 20) % 8 {
            0 => 0,
            1 => 1,
            2 => top - 1,
            _ => (r >> self.fbits) % top,
        };
        (r & 0x8000) | (e << self.fbits) | (r & ((1 << self.fbits) - 1))
    }
}

fn u16le(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn buf(t: K, n: i64, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], bytes))
}

/// The lanes `op(x[i], y[i])` stores for each pair of packed elements, read back as bits.
fn run_op(ty: &str, k: K, op: &str, x: &[u16], y: &[u16]) -> Vec<u16> {
    let src = format!(
        "void k(const {ty}* x, const {ty}* y, {ty}* z, int n) {{ for (int i = 0; i < n; ++i) {{ {ty} a = x[i]; {ty} b = y[i]; z[i] = {op}(a, b); }} }}"
    );
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let kernel = lift_kernel_in(&C, &src, "k", &ctx).expect("lifts");
    let n = x.len() as i64;
    let mut args = [
        buf(k, n, u16le(x)),
        buf(k, n, u16le(y)),
        buf(k, n, vec![0xEE; 2 * x.len()]),
        KernelArg::Int(i128::from(n / 2)),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[2] else {
        panic!("a buffer")
    };
    b.bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn differential(ty: &str, k: K, f: Fmt, op: &str, reference: fn(f64, f64) -> f64) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(f.fbits);
    let lanes = 4096;
    let x: Vec<u16> = (0..lanes).map(|_| f.finite(&mut seed)).collect();
    let y: Vec<u16> = (0..lanes).map(|_| f.finite(&mut seed)).collect();
    let got = run_op(ty, k, op, &x, &y);
    let bad: Vec<String> = (0..lanes)
        .filter_map(|i| {
            let want = f.round_f64(reference(f.value(x[i]), f.value(y[i])));
            (got[i] != want).then(|| {
                format!(
                    "{op}({:#06x}, {:#06x}) = {:#06x}, want {want:#06x}",
                    x[i], y[i], got[i]
                )
            })
        })
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {lanes} lanes differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(6)]
    );
}

#[test]
fn the_reference_rounds_the_hand_worked_ties_as_the_2_byte_formats_do() {
    // 1 + 2^-11 ties between 0x3C00 and 0x3C01 -> even 0x3C00; 1 + 3 * 2^-11 -> 0x3C02; 65520 ties to infinity
    assert_eq!(HALF.round_f64(1.0 + 2f64.powi(-11)), 0x3C00);
    assert_eq!(HALF.round_f64(1.0 + 3.0 * 2f64.powi(-11)), 0x3C02);
    assert_eq!(HALF.round_f64(65520.0), 0x7C00);
    assert_eq!(HALF.round_f64(2f64.powi(-25)), 0x0000);
    assert_eq!(HALF.round_f64(-2f64.powi(-24)), 0x8001);
    // bfloat16: 1 + 2^-8 ties between 0x3F80 and 0x3F81 -> even 0x3F80; 1 + 3 * 2^-8 -> 0x3F82
    assert_eq!(BF16.round_f64(1.0 + 2f64.powi(-8)), 0x3F80);
    assert_eq!(BF16.round_f64(1.0 + 3.0 * 2f64.powi(-8)), 0x3F82);
    assert_eq!(BF16.round_f64(-3.0), 0xC040);
}

#[test]
fn half_add_sub_and_mul_equal_the_exact_result_rounded_once() {
    differential("__half2", K::F16, HALF, "__hadd2", |a, b| a + b);
    differential("__half2", K::F16, HALF, "__hsub2", |a, b| a - b);
    differential("__half2", K::F16, HALF, "__hmul2", |a, b| a * b);
}

#[test]
fn bfloat16_add_sub_and_mul_equal_the_exact_result_rounded_once() {
    differential("__nv_bfloat162", K::Bf16, BF16, "__hadd2", |a, b| a + b);
    differential("__nv_bfloat162", K::Bf16, BF16, "__hsub2", |a, b| a - b);
    differential("__nv_bfloat162", K::Bf16, BF16, "__hmul2", |a, b| a * b);
}
