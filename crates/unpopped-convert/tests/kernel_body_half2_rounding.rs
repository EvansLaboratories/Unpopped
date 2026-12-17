// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__half2` and `__nv_bfloat162`: the rounding of the 2-byte lanes, the vector conversions and the lane extractions, probed.**
//! The companion of `kernel_body_half2_vectors.rs`. Each expected value is worked out by hand from the encodings (half: 1 sign, 5
//! exponent bits with bias 15, 10 fraction bits; bfloat16: the high 16 bits of the float) at the tie, the subnormal, the overflow
//! and the NaN, since the lanes are 2 bytes and a wrong width or a wrong rounding shows only there.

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

fn lift(src: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, src, "k", &ctx).map_err(|e| e.to_string())
}

fn u16le(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn buf(t: K, n: i64, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], bytes))
}

fn bytes_of(a: &KernelArg) -> Vec<u8> {
    let KernelArg::Buffer(b) = a else {
        panic!("a buffer")
    };
    b.bytes.clone()
}

fn run(src: &str, args: &mut [KernelArg]) -> Result<(), String> {
    let k = lift(src)?;
    run_launch(&k, args).map_err(|e| format!("{e:?}"))
}

/// The two half lanes `__floats2half2_rn(a, b)` stores, as bits.
fn half_bits(a: f32, b: f32) -> Vec<u8> {
    let src = "void k(__half2* y, float a, float b) { y[0] = __floats2half2_rn(a, b); }";
    let mut args = [
        buf(K::F16, 2, vec![0xEE; 4]),
        KernelArg::Float(f64::from(a)),
        KernelArg::Float(f64::from(b)),
    ];
    run(src, &mut args).expect("runs");
    bytes_of(&args[0])
}

/// The two bfloat16 lanes `__floats2bfloat162_rn(a, b)` stores, as bits.
fn bf16_bits(a: f32, b: f32) -> Vec<u8> {
    let src = "void k(__nv_bfloat162* y, float a, float b) { y[0] = __floats2bfloat162_rn(a, b); }";
    let mut args = [
        buf(K::Bf16, 2, vec![0xEE; 4]),
        KernelArg::Float(f64::from(a)),
        KernelArg::Float(f64::from(b)),
    ];
    run(src, &mut args).expect("runs");
    bytes_of(&args[0])
}

#[test]
fn half_lanes_round_to_nearest_even_at_the_tie_the_subnormal_and_the_overflow() {
    // 1 + 2^-11 is halfway between 0x3C00 and 0x3C01: ties to even -> 0x3C00; 1 + 3 * 2^-11 is halfway between 0x3C01 and 0x3C02:
    // -> 0x3C02 (even)
    assert_eq!(
        half_bits(1.0 + 2f32.powi(-11), 1.0 + 3.0 * 2f32.powi(-11)),
        u16le(&[0x3C00, 0x3C02])
    );
    // 2^-24 is the smallest half subnormal (0x0001); 2^-25 is halfway to zero: ties to even -> 0x0000
    assert_eq!(
        half_bits(2f32.powi(-24), 2f32.powi(-25)),
        u16le(&[0x0001, 0x0000])
    );
    // 65504 is the largest half (0x7BFF); 65520 is halfway to 65536: ties to even -> infinity (0x7C00)
    assert_eq!(half_bits(65504.0, 65520.0), u16le(&[0x7BFF, 0x7C00]));
    // -0.0 keeps its sign (0x8000); a NaN stays a NaN (exponent all ones, a nonzero fraction)
    let b = half_bits(-0.0, f32::NAN);
    let (z, n) = (
        u16::from_le_bytes([b[0], b[1]]),
        u16::from_le_bytes([b[2], b[3]]),
    );
    assert_eq!(z, 0x8000);
    assert!(n & 0x7C00 == 0x7C00 && n & 0x03FF != 0, "{n:#06x}");
}

#[test]
fn bfloat16_lanes_round_to_nearest_even_and_keep_the_float_range() {
    // 0x3F80_8000 is the tie below 0x3F81 (odd): up to the even 0x3F82 is wrong, the tie goes to even 0x3F80; 0x3F81_8000 -> 0x3F82
    let f = f32::from_bits;
    assert_eq!(
        bf16_bits(f(0x3F80_8000), f(0x3F81_8000)),
        u16le(&[0x3F80, 0x3F82])
    );
    // a value past the half range is finite in bfloat16: 70000 = 0x4788_B800 -> 0x4789 (the dropped 0xB800 is above half)
    assert_eq!(
        bf16_bits(70000.0, -70000.0),
        u16le(&[0x4789, 0x4789 | 0x8000])
    );
    // infinity stays infinity (0x7F80), and a NaN stays a NaN (exponent all ones, a nonzero fraction)
    let b = bf16_bits(f32::INFINITY, f32::NAN);
    let (i, n) = (
        u16::from_le_bytes([b[0], b[1]]),
        u16::from_le_bytes([b[2], b[3]]),
    );
    assert_eq!(i, 0x7F80);
    assert!(n & 0x7F80 == 0x7F80 && n & 0x007F != 0, "{n:#06x}");
}

#[test]
fn the_vector_conversions_move_each_lane_between_the_2_byte_type_and_float() {
    // bfloat16 bits 0x3FC0 = 1.5 and 0xC120 = -10.0; half bits 0x3E00 = 1.5 and 0xC900 = -10.0
    let src = "void k(const __nv_bfloat162* x, const __half2* h, float* o) { float2 a = __bfloat1622float2(x[0]); float2 b = __half22float2(h[0]); o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y; }";
    let mut args = [
        buf(K::Bf16, 2, u16le(&[0x3FC0, 0xC120])),
        buf(K::F16, 2, u16le(&[0x3E00, 0xC900])),
        buf(K::F32, 4, vec![0; 16]),
    ];
    run(src, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[2]), f32le(&[1.5, -10.0, 1.5, -10.0]));
    // and back: float2 -> bfloat162 (round to even) and float2 -> half2
    let src = "void k(const float* x, __nv_bfloat162* y, __half2* z) { float2 v = make_float2(x[0], x[1]); y[0] = __float22bfloat162_rn(v); z[0] = __float22half2_rn(v); }";
    let mut args = [
        buf(K::F32, 2, f32le(&[1.5, -10.0])),
        buf(K::Bf16, 2, vec![0xEE; 4]),
        buf(K::F16, 2, vec![0xEE; 4]),
    ];
    run(src, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0x3FC0, 0xC120]));
    assert_eq!(bytes_of(&args[2]), u16le(&[0x3E00, 0xC900]));
}

#[test]
fn a_bfloat162_halves_pack_keeps_the_bits_and_the_extractions_agree_on_a_local_and_a_pack_call() {
    // __halves2bfloat162(hi_lane, lo_lane): the two bfloat16 values packed as they are (1.0 = 0x3F80, -3.0 = 0xC040), then read
    // through a local and through the pack call itself
    let src = "void k(const __nv_bfloat162* x, __nv_bfloat162* y, float* o) { __nv_bfloat162 v = x[0]; y[0] = __halves2bfloat162(__high2bfloat16(v), __low2bfloat16(v)); o[0] = __low2float(v); o[1] = __high2float(v); o[2] = __low2float(__halves2bfloat162(__high2bfloat16(v), __low2bfloat16(v))); }";
    let mut args = [
        buf(K::Bf16, 2, u16le(&[0x3F80, 0xC040])),
        buf(K::Bf16, 2, vec![0xEE; 4]),
        buf(K::F32, 3, vec![0; 12]),
    ];
    run(src, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0xC040, 0x3F80]));
    assert_eq!(bytes_of(&args[2]), f32le(&[1.0, -3.0, -3.0]));
}

#[test]
fn a_packing_call_declines_by_name_for_an_argument_of_the_wrong_type_or_count() {
    let l = |body: &str| lift(&format!("void k(float* o, float a, int n) {{ {body} }}"));
    // a half argument to the float packer, a float argument to the halves packer, three arguments
    let e = l(
        "__half h = __float2half(a); __half2 v = __floats2half2_rn(h, h); o[0] = __low2float(v);",
    )
    .expect_err("half to the float packer");
    assert!(e.contains("argument of a packing call"), "{e}");
    let e = l("__half2 v = __halves2half2(a, a); o[0] = __low2float(v);")
        .expect_err("float to the halves packer");
    assert!(e.contains("argument of a packing call"), "{e}");
    let e = l("__half2 v = __floats2half2_rn(a, a, a); o[0] = __low2float(v);")
        .expect_err("three arguments");
    assert!(e.contains("two arguments"), "{e}");
    // the controls lift
    assert!(l("__half2 v = __floats2half2_rn(a, a); o[0] = __low2float(v);").is_ok());
    assert!(l("__nv_bfloat162 v = __floats2bfloat162_rn(a, a); o[0] = __high2float(v);").is_ok());
}

#[test]
fn a_lane_extraction_straight_from_a_bfloat162_memory_element_declines_rather_than_misreads() {
    // `x[0]` has no declared lane type at the call, so it is read as a half2 and the bfloat162 element is refused by name; the
    // same element read into a local first lifts (the test above). A refusal, never a wrong value.
    let e = lift("void k(const __nv_bfloat162* x, float* o) { o[0] = __low2float(x[0]); }")
        .expect_err("memory element");
    assert!(
        e.contains("a read of a 2-lane Bf16 vector as a 2-lane F16 vector"),
        "{e}"
    );
    assert!(
        lift("void k(const __nv_bfloat162* x, float* o) { __nv_bfloat162 v = x[0]; o[0] = __low2float(v); }")
            .is_ok()
    );
    // and the half2 element straight from memory lifts
    assert!(lift("void k(const __half2* x, float* o) { o[0] = __low2float(x[0]); }").is_ok());
}

#[test]
fn an_extraction_straight_from_a_packing_call_keeps_the_pack_s_lane_type() {
    // 1.00390625 = 0x3F808000 rounds to bfloat16 0x3F80 = 1.0 (a half read would give 1.00390625 rounded as a half: 1.0 too, so the
    // second lane tells them apart: 3.140625 = 0x4049 is exact in bfloat16 but not in half)
    let src = "void k(float* o, float a, float b) { o[0] = __low2float(__floats2bfloat162_rn(a, b)); o[1] = __high2float(__floats2bfloat162_rn(a, b)); }";
    let mut args = [
        buf(K::F32, 2, vec![0; 8]),
        KernelArg::Float(f64::from(f32::from_bits(0x4049_0FDB))),
        KernelArg::Float(f64::from(f32::from_bits(0x4049_0FDB))),
    ];
    run(src, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[0]), f32le(&[3.140_625, 3.140_625]));
}

#[test]
fn a_lane_extraction_carries_a_signalling_nan_payload_unchanged() {
    // half 0x7C01 and 0x7D55 (exponent all ones, nonzero fraction): taken out of the lane and stored again with the same bits
    let src = "void k(const __half2* x, __half* o) { __half2 v = x[0]; o[0] = __low2half(v); o[1] = __high2half(v); }";
    let mut args = [
        buf(K::F16, 2, u16le(&[0x7C01, 0x7D55])),
        buf(K::F16, 2, vec![0; 4]),
    ];
    run(src, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0x7C01, 0x7D55]));
}

#[test]
fn a_three_lane_2_byte_vector_and_a_four_lane_one_from_a_two_lane_pack_decline_by_name() {
    for t in ["half3", "__half3", "__nv_bfloat163"] {
        let e = lift(&format!("void k(float* o, float a) {{ {t} v; o[0] = a; }}")).expect_err(t);
        assert!(e.contains(&format!("the type `{t}` is not lifted")), "{e}");
    }
    let e = lift(
        "void k(float* o, float a) { half4 v = __floats2half2_rn(a, a); o[0] = __low2float(v); }",
    )
    .expect_err("a two-lane pack into a four-lane vector");
    assert!(
        e.contains("neither `make_<type>(...)` nor a vector local"),
        "{e}"
    );
}
