// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__half2` and `__nv_bfloat162` as two-lane vectors of 2-byte values** (ROADMAP U19, the packed-half wall): the types, the packing
//! calls (`__floats2half2_rn`, `__floats2bfloat162_rn`, `__halves2half2`, `__halves2bfloat162`), the lane extractions (`__low2float`,
//! `__high2float`, `__low2half`, `__high2half`, `__low2bfloat16`, `__high2bfloat16`) and plain lane arithmetic. A packed value is two
//! scalar lanes; nothing here is a packed instruction. Every kernel runs on the oracle against values worked out by hand from the
//! 2-byte encodings (half: 1 sign, 5 exponent bias 15, 10 fraction; bfloat16: the high 16 bits of the float).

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

fn f32le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16le(v: &[u16]) -> Vec<u8> {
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

fn run(src: &str, args: &mut [KernelArg]) {
    let k = lift(src).expect("lifts");
    run_launch(&k, args).expect("runs");
}

#[test]
fn a_half2_packed_from_floats_is_two_rounded_lanes() {
    // 1.5 and -2.25 are exact in half; 0.1f rounds to 0x2E66 = 0.0999755859375; 70000 overflows to +inf
    let src = "void k(float* o, float a, float b) { __half2 v = __floats2half2_rn(a, b); o[0] = __low2float(v); o[1] = __high2float(v); }";
    for (a, b, want) in [
        (1.5f32, -2.25f32, [1.5f32, -2.25]),
        (0.1, 0.1, [0.099_975_586, 0.099_975_586]),
        (70000.0, -70000.0, [f32::INFINITY, f32::NEG_INFINITY]),
    ] {
        let mut args = [
            buf(K::F32, 2, vec![0; 8]),
            KernelArg::Float(f64::from(a)),
            KernelArg::Float(f64::from(b)),
        ];
        run(src, &mut args);
        assert_eq!(bytes_of(&args[0]), f32le(&want), "{a} {b}");
    }
}

#[test]
fn a_bfloat162_packed_from_floats_rounds_to_even_in_the_high_half() {
    // 3.14159274 = 0x40490FDB -> high half 0x4049 (3.140625) since the dropped 0x0FDB is below half; -0.5 is exact (0xBF00);
    // 1.00390625 = 0x3F808000 is exactly halfway between 0x3F80 and 0x3F81: ties to even -> 0x3F80 = 1.0
    let src = "void k(float* o, float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); o[0] = __low2float(v); o[1] = __high2float(v); }";
    let f = f32::from_bits;
    for (a, b, want) in [
        (f(0x4049_0FDB), -0.5f32, [3.140_625f32, -0.5]),
        (f(0x3F80_8000), f(0x3F81_8000), [1.0, 1.015_625]),
    ] {
        let mut args = [
            buf(K::F32, 2, vec![0; 8]),
            KernelArg::Float(f64::from(a)),
            KernelArg::Float(f64::from(b)),
        ];
        run(src, &mut args);
        assert_eq!(bytes_of(&args[0]), f32le(&want), "{a} {b}");
    }
}

#[test]
fn a_half2_read_from_memory_is_summed_lane_by_lane() {
    // x as half bits: 1.0 = 0x3C00, 2.0 = 0x4000, 0.5 = 0x3800, -1.0 = 0xBC00 -> pairs (1,2) and (0.5,-1)
    let src = "void k(const __half2* x, float* o) { for (int i = 0; i < 2; ++i) { __half2 v = x[i]; o[i] = __low2float(v) + __high2float(v); } }";
    let mut args = [
        buf(K::F16, 4, u16le(&[0x3C00, 0x4000, 0x3800, 0xBC00])),
        buf(K::F32, 2, vec![0; 8]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), f32le(&[3.0, -0.5]));
}

#[test]
fn a_bfloat162_read_from_memory_is_summed_lane_by_lane() {
    // bfloat16 bits: 1.0 = 0x3F80, 2.0 = 0x4000, 0.5 = 0x3F00, -3.0 = 0xC040
    let src = "void k(const __nv_bfloat162* x, float* o) { for (int i = 0; i < 2; ++i) { __nv_bfloat162 v = x[i]; o[i] = __low2float(v) * __high2float(v); } }";
    let mut args = [
        buf(K::Bf16, 4, u16le(&[0x3F80, 0x4000, 0x3F00, 0xC040])),
        buf(K::F32, 2, vec![0; 8]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), f32le(&[2.0, -1.5]));
}

#[test]
fn a_packed_value_is_stored_as_two_2_byte_lanes() {
    // __halves2half2 packs two halves as they are: 2.0 (0x4000) and 1.0 (0x3C00) swapped from the input pair
    let src = "void k(const __half2* x, __half2* y) { __half2 v = x[0]; y[0] = __halves2half2(__high2half(v), __low2half(v)); }";
    let mut args = [
        buf(K::F16, 2, u16le(&[0x3C00, 0x4000])),
        buf(K::F16, 2, vec![0xEE; 4]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), u16le(&[0x4000, 0x3C00]));
    // and the bfloat16 pair from floats, stored: 1.0 = 0x3F80, -2.0 = 0xC000
    let src = "void k(__nv_bfloat162* y, float a, float b) { y[0] = __floats2bfloat162_rn(a, b); }";
    let mut args = [
        buf(K::Bf16, 2, vec![0xEE; 4]),
        KernelArg::Float(1.0),
        KernelArg::Float(-2.0),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[0]), u16le(&[0x3F80, 0xC000]));
}

#[test]
fn the_bfloat16_lane_extractions_keep_the_lane_type() {
    let src = "void k(const __nv_bfloat162* x, __nv_bfloat16* o) { __nv_bfloat162 v = x[0]; o[0] = __high2bfloat16(v); o[1] = __low2bfloat16(v); }";
    let mut args = [
        buf(K::Bf16, 2, u16le(&[0x3F80, 0xC040])),
        buf(K::Bf16, 2, vec![0; 4]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), u16le(&[0xC040, 0x3F80]));
}

#[test]
fn a_fused_packed_operation_and_foreign_arguments_still_decline_by_name() {
    // `__hfma2` is a fused packed operation, not two scalar operations: not lifted (`__hadd2` and the like lift, see kernel_body_half2_arith.rs)
    let e = lift("void k(float* o, float a) { __half2 v = __floats2half2_rn(a, a); __half2 w = __hfma2(v, v, v); o[0] = __low2float(w); }")
        .expect_err("packed add");
    assert!(e.contains("__hfma2") || e.contains("vector value"), "{e}");
    // a packing call over a non-float argument names the type it wants
    let e = lift(
        "void k(float* o, int a) { __half2 v = __floats2half2_rn(a, a); o[0] = __low2float(v); }",
    )
    .expect_err("int args");
    assert!(e.contains("packing call"), "{e}");
    // the control with floats lifts
    assert!(lift("void k(float* o, float a) { __half2 v = __floats2half2_rn(a, a); o[0] = __low2float(v); }").is_ok());
}

#[test]
fn a_lane_taken_straight_from_a_bfloat162_memory_element_reads_it_as_bfloat16() {
    // 1.0 = 0x3F80, 2.0 = 0x4000, 0.5 = 0x3F00, -3.0 = 0xC040: read as half the same bits would be other numbers
    let src = "void k(const __nv_bfloat162* x, float* o) { for (int i = 0; i < 2; ++i) { o[i] = __low2float(x[i]) + __high2float(x[i]); } }";
    let mut args = [
        buf(K::Bf16, 4, u16le(&[0x3F80, 0x4000, 0x3F00, 0xC040])),
        buf(K::F32, 2, vec![0; 8]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), f32le(&[3.0, -2.5]));
    // the half2 element still reads as half: 1.0 = 0x3C00, 2.0 = 0x4000
    let src =
        "void k(const __half2* x, float* o) { o[0] = __low2float(x[0]) + __high2float(x[0]); }";
    let mut args = [
        buf(K::F16, 2, u16le(&[0x3C00, 0x4000])),
        buf(K::F32, 1, vec![0; 4]),
    ];
    run(src, &mut args);
    assert_eq!(bytes_of(&args[1]), f32le(&[3.0]));
}
