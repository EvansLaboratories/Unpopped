// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__hadd2`, `__hsub2` and `__hmul2` on `__half2` and `__nv_bfloat162`, lowered to two scalar operations** (never a packed
//! instruction): each lane is widened to f32, operated on, and narrowed back to the 2-byte type, which equals the 2-byte operation's own
//! rounding. Every value is worked out by hand from the 2-byte encodings; `__hfma2` stays declined by name.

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

/// `op(a, b)` of two packed values built from floats, read back lane by lane as floats.
fn lanewise(ty: &str, pack: &str, op: &str, a: [f32; 2], b: [f32; 2]) -> Vec<u8> {
    let src = format!(
        "void k(float* o, float a0, float a1, float b0, float b1) {{ {ty} a = {pack}(a0, a1); {ty} b = {pack}(b0, b1); {ty} r = {op}(a, b); o[0] = __low2float(r); o[1] = __high2float(r); }}"
    );
    let k = lift(&src).expect("lifts");
    let mut args = [
        buf(K::F32, 2, vec![0; 8]),
        KernelArg::Float(f64::from(a[0])),
        KernelArg::Float(f64::from(a[1])),
        KernelArg::Float(f64::from(b[0])),
        KernelArg::Float(f64::from(b[1])),
    ];
    run_launch(&k, &mut args).expect("runs");
    bytes_of(&args[0])
}

const H: (&str, &str) = ("__half2", "__floats2half2_rn");
const B: (&str, &str) = ("__nv_bfloat162", "__floats2bfloat162_rn");

#[test]
fn half2_add_sub_mul_work_lane_by_lane_with_half_rounding() {
    // (1.5, -2.25) + (0.25, 2.25) = (1.75, 0); (3, 0.5) - (5, -4) = (-2, 4.5); (3, 0.5) * (5, -4) = (15, -2)
    let (t, p) = H;
    assert_eq!(
        lanewise(t, p, "__hadd2", [1.5, -2.25], [0.25, 2.25]),
        f32le(&[1.75, 0.0])
    );
    assert_eq!(
        lanewise(t, p, "__hsub2", [3.0, 0.5], [5.0, -4.0]),
        f32le(&[-2.0, 4.5])
    );
    assert_eq!(
        lanewise(t, p, "__hmul2", [3.0, 0.5], [5.0, -4.0]),
        f32le(&[15.0, -2.0])
    );
    // 2048 + 1 = 2049 is halfway between the halves 2048 and 2050 (spacing 2): ties to even = 2048; 300 * 300 overflows to +inf
    assert_eq!(
        lanewise(t, p, "__hadd2", [2048.0, 2048.0], [1.0, 3.0]),
        f32le(&[2048.0, 2052.0])
    );
    assert_eq!(
        lanewise(t, p, "__hmul2", [300.0, -300.0], [300.0, 300.0]),
        f32le(&[f32::INFINITY, f32::NEG_INFINITY])
    );
}

#[test]
fn bfloat162_add_sub_mul_work_lane_by_lane_with_bfloat16_rounding() {
    // (1, 2) - (0.5, 3) = (0.5, -1); (3, 0.5) * (5, -4) = (15, -2); 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties to even = 1;
    // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties to even = 1 + 2^-6 = 1.015625
    let (t, p) = B;
    assert_eq!(
        lanewise(t, p, "__hsub2", [1.0, 2.0], [0.5, 3.0]),
        f32le(&[0.5, -1.0])
    );
    assert_eq!(
        lanewise(t, p, "__hmul2", [3.0, 0.5], [5.0, -4.0]),
        f32le(&[15.0, -2.0])
    );
    let tiny = f32::from_bits(0x3B80_0000); // 2^-8
    assert_eq!(
        lanewise(t, p, "__hadd2", [1.0, 1.0], [tiny, 3.0 * tiny]),
        f32le(&[1.0, 1.015_625])
    );
}

#[test]
fn packed_arithmetic_reads_memory_and_stores_two_lanes() {
    // half bits: 3 = 0x4200, 5 = 0x4500, 0.5 = 0x3800, -4 = 0xC400; products 15 = 0x4B80, -2 = 0xC000
    let src = "void k(const __half2* x, __half2* y) { y[0] = __hmul2(x[0], x[1]); }";
    let k = lift(src).expect("lifts");
    let mut args = [
        buf(K::F16, 4, u16le(&[0x4200, 0x3800, 0x4500, 0xC400])),
        buf(K::F16, 2, vec![0xEE; 4]),
    ];
    run_launch(&k, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0x4B80, 0xC000]));
    // bfloat16 bits: 3 = 0x4040, 5 = 0x40A0, 0.5 = 0x3F00, -4 = 0xC080; products 15 = 0x4170, -2 = 0xC000
    let src = "void k(const __nv_bfloat162* x, __nv_bfloat162* y) { y[0] = __hmul2(x[0], x[1]); }";
    let k = lift(src).expect("lifts");
    let mut args = [
        buf(K::Bf16, 4, u16le(&[0x4040, 0x3F00, 0x40A0, 0xC080])),
        buf(K::Bf16, 2, vec![0xEE; 4]),
    ];
    run_launch(&k, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0x4170, 0xC000]));
}

#[test]
fn a_nested_call_keeps_the_lane_type_and_a_fused_multiply_add_still_declines() {
    // the lane read straight off an arithmetic call over bfloat162 values
    let src = "void k(float* o, float a, float b) { __nv_bfloat162 x = __floats2bfloat162_rn(a, b); o[0] = __low2float(__hadd2(x, x)); o[1] = __high2float(__hmul2(x, x)); }";
    let k = lift(src).expect("lifts");
    let mut args = [
        buf(K::F32, 2, vec![0; 8]),
        KernelArg::Float(1.5),
        KernelArg::Float(-2.0),
    ];
    run_launch(&k, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[0]), f32le(&[3.0, 4.0]));
    let e = lift("void k(float* o, float a) { __half2 v = __floats2half2_rn(a, a); __half2 w = __hfma2(v, v, v); o[0] = __low2float(w); }").expect_err("fma");
    assert!(e.contains("vector value"), "{e}");
    // a packed add over mixed lane types is declined (a half2 and a bfloat162 are different types)
    let e = lift("void k(float* o, float a) { __half2 v = __floats2half2_rn(a, a); __nv_bfloat162 u = __floats2bfloat162_rn(a, a); __half2 w = __hadd2(v, u); o[0] = __low2float(w); }").expect_err("mixed");
    assert!(e.contains("vector"), "{e}");
}
