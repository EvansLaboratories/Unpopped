// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A one-byte E4M3 struct compared through its own operators** (device path: `__CUDA_ARCH__` is defined) (the shape of the Baracuda `sort_block_kernel`'s `Fp8E4M3Sort`): a
//! struct with `as_float()` (the host decode of an E4M3 byte: sign, 4-bit exponent bias 7, 3-bit fraction, NaN at exponent 0xF and
//! fraction 7), member `operator<`, `operator>` and `operator==`, passed by value into a templated comparator that calls an
//! overloaded `order_key` (the generic one returns the struct itself) and compares the keys, `ka != ka` being the NaN test through
//! the rewritten `operator==`. The widening is plain arithmetic in the lifted kernel; nothing here is a hardware convert.
//!
//! Every expected value comes from an independent decode written in this file (`e4m3`), checked against all 256 byte patterns.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{FieldLayout, Frontend, LiftContext, StructLayout, lift_kernel_in};
use unpopped_vocab::ElementKind as K;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const FP8: &str = "struct Fp8 {
    unsigned char bits;
    float as_float() const {
#if defined(__CUDA_ARCH__)
        __half_raw raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
        return __half2float(__half(raw));
#else
        return -1.0f;
#endif
    }
    bool operator<(const Fp8& other) const { return as_float() < other.as_float(); }
    bool operator>(const Fp8& other) const { return as_float() > other.as_float(); }
    bool operator==(const Fp8& other) const { return as_float() == other.as_float(); }
};
";

const KEYS: &str = "template <typename T>
T order_key(T v) { return v; }
float order_key(float v) { return v; }
template <typename T, int ORDER>
bool precedes(T a, T b, int ia, int ib) {
    const auto ka = order_key(a);
    const auto kb = order_key(b);
    const bool a_nan = (ka != ka);
    const bool b_nan = (kb != kb);
    const bool a_lt_b = (!a_nan && b_nan) || (ka < kb);
    const bool b_lt_a = (a_nan && !b_nan) || (kb < ka);
    if ((ORDER) == 1) {
        if (a_lt_b) return true;
        if (b_lt_a) return false;
    } else {
        if (b_lt_a) return true;
        if (a_lt_b) return false;
    }
    return ia < ib;
}
";

/// The rank of each element: how many elements precede it. One thread, row `row` of width `n`.
const RANK: &str = "template <typename T, int ORDER>
void k(const T* x, int* out, int n) {
    int row = 0;
    const T* x_row = x + (long long)row * (long long)n;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int j = 0; j < n; ++j) {
            T a = x_row[j];
            T b = x_row[i];
            if (precedes<T, ORDER>(a, b, j, i)) { r += 1; }
        }
        out[i] = r;
    }
}";

const DECODE: &str = "template <typename T>
void k(const T* x, float* out, int n) {
    const T* x_row = x;
    for (int i = 0; i < n; ++i) { T v = x_row[i]; out[i] = v.as_float(); }
}";

fn layout() -> StructLayout {
    StructLayout::new(1, vec![FieldLayout::new("bits", 0, "unsigned char", 1)])
}

fn lift(body: &str, order: Option<i64>) -> Result<unpopped::kernel::KernelFn, String> {
    let mut ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_type("T", "Fp8")
        .with_define("__CUDA_ARCH__", 900)
        .with_struct_layout("Fp8", layout());
    if let Some(o) = order {
        ctx = ctx.with_const("ORDER", o);
    }
    lift_kernel_in(&C, &format!("{FP8}{KEYS}{body}"), "k", &ctx).map_err(|e| e.to_string())
}

/// An independent decode of an E4M3 byte (OCP: bias 7, no infinity, NaN at 0x7F and 0xFF).
fn e4m3(b: u8) -> f32 {
    let (s, e, m) = (b >> 7, i32::from((b >> 3) & 0xF), f32::from(b & 7));
    let v = if e == 0xF && b & 7 == 7 {
        return f32::NAN;
    } else if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if s == 1 { -v } else { v }
}

fn run_ranks(bytes: &[u8], order: i64) -> Vec<i32> {
    let k = lift(RANK, Some(order)).expect("lifts");
    let n = bytes.len() as i64;
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(K::U8, vec![n], vec![1], bytes.to_vec())),
        KernelArg::Buffer(TypedBuffer::new(
            K::I32,
            vec![n],
            vec![1],
            vec![0; 4 * bytes.len()],
        )),
        KernelArg::Int(i128::from(n)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The ranks by the numeric order: NaN largest, ties (including -0 and +0) by index; `descending` puts larger first.
fn reference_ranks(bytes: &[u8], descending: bool) -> Vec<i32> {
    let key = |b: u8| e4m3(b);
    (0..bytes.len())
        .map(|i| {
            (0..bytes.len())
                .filter(|&j| {
                    let (a, b) = (key(bytes[j]), key(bytes[i]));
                    let (an, bn) = (a.is_nan(), b.is_nan());
                    let lt = (!an && bn) || (a < b);
                    let gt = (an && !bn) || (b < a);
                    if descending {
                        if gt {
                            return true;
                        }
                        if lt {
                            return false;
                        }
                    } else {
                        if lt {
                            return true;
                        }
                        if gt {
                            return false;
                        }
                    }
                    j < i
                })
                .count() as i32
        })
        .collect()
}

#[test]
fn as_float_decodes_every_one_of_the_256_byte_patterns() {
    let k = lift(DECODE, None).expect("lifts");
    let all: Vec<u8> = (0..=255).collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(K::U8, vec![256], vec![1], all.clone())),
        KernelArg::Buffer(TypedBuffer::new(K::F32, vec![256], vec![1], vec![0; 1024])),
        KernelArg::Int(256),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[1] else {
        panic!("a buffer")
    };
    for (b, c) in all.iter().zip(o.bytes.chunks(4)) {
        let got = f32::from_le_bytes(c.try_into().unwrap());
        let want = e4m3(*b);
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "byte {b:#04x}: got {got} want {want}"
        );
    }
    // the spot values the layout cares about: signed zero, the smallest subnormal, one, the largest finite, both NaNs
    assert_eq!(e4m3(0x00).to_bits(), 0);
    assert_eq!(e4m3(0x80).to_bits(), 0x8000_0000);
    assert_eq!(e4m3(0x01), 2f32.powi(-9));
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x7E), 448.0);
    assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
}

#[test]
fn the_ranks_follow_the_numeric_order_not_the_bytes() {
    // 1.0, 2.0, 0.5, -1.0, NaN, +0, -0, the smallest subnormal
    let bytes = [0x38u8, 0x40, 0x30, 0xB8, 0x7F, 0x00, 0x80, 0x01];
    for (order, descending) in [(0, true), (1, false)] {
        let got = run_ranks(&bytes, order);
        assert_eq!(got, reference_ranks(&bytes, descending), "order {order}");
    }
    // descending: NaN first (rank 0), then 2.0, 1.0, 0.5, the subnormal, the zeros by index, -1.0 last
    assert_eq!(run_ranks(&bytes, 0), vec![2, 1, 3, 7, 0, 5, 6, 4]);
    // a bitwise compare of the bytes would rank -1.0 (0xB8) and -0 (0x80) above everything: the numeric ranks differ
    let bitwise: Vec<i32> = (0..bytes.len())
        .map(|i| {
            (0..bytes.len())
                .filter(|&j| bytes[j] > bytes[i] || (bytes[j] == bytes[i] && j < i))
                .count() as i32
        })
        .collect();
    assert_ne!(run_ranks(&bytes, 0), bitwise);
}

#[test]
fn a_spread_of_the_byte_patterns_ranks_as_the_independent_reference_does() {
    // every fifth pattern, plus the ones the ordering turns on: both zeros, both NaNs, the extremes and the subnormal edge
    let mut all: Vec<u8> = (0..=255u8).step_by(5).collect();
    all.extend([
        0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x81, 0x07, 0x08, 0x87, 0x88,
    ]);
    assert_eq!(run_ranks(&all, 0), reference_ranks(&all, true));
    assert_eq!(run_ranks(&all, 1), reference_ranks(&all, false));
}

const WIDEN: &str = "void k(const unsigned char* x, float* out, int n) {
    __half_raw raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(x[0]), FORMAT);
    out[0] = __half2float(__half(raw));
}";

fn lift_widen(text: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, text, "k", &ctx).map_err(|e| e.to_string())
}

#[test]
fn only_the_e4m3_format_of_a_byte_lifts_and_anything_else_declines_by_name() {
    assert!(lift_widen(&WIDEN.replace("FORMAT", "__NV_E4M3")).is_ok());
    let e5 = lift_widen(&WIDEN.replace("FORMAT", "__NV_E5M2")).expect_err("E5M2 is not lifted");
    assert!(
        e5.contains("`__NV_E4M3`"),
        "names the format it takes: {e5}"
    );
    // a float argument is not a byte
    let float_arg = WIDEN
        .replace("FORMAT", "__NV_E4M3")
        .replace("static_cast<__nv_fp8_storage_t>(x[0])", "1.0f");
    let why = lift_widen(&float_arg).expect_err("a float is not a byte");
    assert!(why.contains("it takes a byte"), "names the argument: {why}");
}
