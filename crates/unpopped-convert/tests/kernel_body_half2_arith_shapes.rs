// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__hadd2`, `__hsub2` and `__hmul2`: the shapes around the call.** Nested calls, a lane taken straight from an arithmetic call,
//! each lane type, mixed lane types and the wrong argument count. Values are worked out by hand from the 2-byte encodings
//! (half 1.0 = 0x3C00, 2.0 = 0x4000, 3.0 = 0x4200, 0.5 = 0x3800; bfloat16 1.0 = 0x3F80, 2.0 = 0x4000, 3.0 = 0x4040, -3.0 = 0xC040).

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

/// Run `body` over `x` (two packed elements of `ty`: lanes a0 a1 b0 b1) into six floats `o`.
fn six(ty: &str, k: K, bits: [u16; 4], body: &str) -> Vec<u8> {
    let src = format!("void k(const {ty}* x, float* o) {{ {ty} a = x[0]; {ty} b = x[1]; {body} }}");
    let kernel = lift(&src).expect("lifts");
    let mut args = [buf(k, 4, u16le(&bits)), buf(K::F32, 6, vec![0; 24])];
    run_launch(&kernel, &mut args).expect("runs");
    bytes_of(&args[1])
}

#[test]
fn a_nested_call_and_a_lane_taken_from_an_arithmetic_call_use_the_arguments_lane_type() {
    // half a = (1, 2), b = (3, 0.5): hmul2(hadd2(a, b), b) = ((1+3)*3, (2+0.5)*0.5) = (12, 1.25), read straight from the call
    let h = six(
        "__half2",
        K::F16,
        [0x3C00, 0x4000, 0x4200, 0x3800],
        "o[0] = __low2float(__hmul2(__hadd2(a, b), b)); o[1] = __high2float(__hmul2(__hadd2(a, b), b));",
    );
    assert_eq!(h[..8], f32le(&[12.0, 1.25])[..]);
    // bfloat16 a = (1, 2), b = (3, -3): hsub2(a, b) = (-2, 5); the lane type of the call is the bfloat162 of its argument
    let b = six(
        "__nv_bfloat162",
        K::Bf16,
        [0x3F80, 0x4000, 0x4040, 0xC040],
        "o[0] = __low2float(__hsub2(a, b)); o[1] = __high2float(__hsub2(a, b));",
    );
    assert_eq!(b[..8], f32le(&[-2.0, 5.0])[..]);
}

#[test]
fn an_arithmetic_result_stored_through_a_local_keeps_each_lane_in_its_own_type() {
    // bfloat162: hadd2(a, b) = (4, -1): high2bfloat16 / low2bfloat16 of the call hold bfloat16 (0xBF80 = -1.0, 0x4080 = 4.0)
    let src = "void k(const __nv_bfloat162* x, __nv_bfloat16* o) { __nv_bfloat162 a = x[0]; __nv_bfloat162 b = x[1]; __nv_bfloat162 r = __hadd2(a, b); o[0] = __low2bfloat16(r); o[1] = __high2bfloat16(r); }";
    let kernel = lift(src).expect("lifts");
    let mut args = [
        buf(K::Bf16, 4, u16le(&[0x3F80, 0x4000, 0x4040, 0xC040])),
        buf(K::Bf16, 2, vec![0; 4]),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    assert_eq!(bytes_of(&args[1]), u16le(&[0x4080, 0xBF80]));
}

#[test]
fn a_call_with_other_than_two_arguments_a_fused_form_and_mixed_lane_types_decline_by_name() {
    let l = |body: &str| {
        lift(&format!(
            "void k(const __half2* x, const __nv_bfloat162* y, float* o) {{ __half2 a = x[0]; __half2 b = x[1]; __nv_bfloat162 c = y[0]; {body} }}"
        ))
    };
    let e = l("__half2 r = __hadd2(a); o[0] = __low2float(r);").expect_err("one argument");
    assert!(e.contains("other than two arguments"), "{e}");
    let e = l("__half2 r = __hadd2(a, b, a); o[0] = __low2float(r);").expect_err("three");
    assert!(e.contains("other than two arguments"), "{e}");
    let e = l("__half2 r = __hfma2(a, b, a); o[0] = __low2float(r);").expect_err("fma");
    assert!(e.contains("__hfma2") || e.contains("vector value"), "{e}");
    let e =
        l("__half2 r = __hadd2(a, c); o[0] = __low2float(r);").expect_err("half2 and bfloat162");
    assert!(
        e.contains("a vector value that is not a vector local of the same type"),
        "{e}"
    );
    // the controls lift
    assert!(l("__half2 r = __hadd2(a, b); o[0] = __low2float(r);").is_ok());
    assert!(l("__nv_bfloat162 r = __hadd2(c, c); o[0] = __low2float(r);").is_ok());
}

#[test]
fn a_pack_call_inside_an_arithmetic_call_keeps_the_bfloat162_lane_type() {
    // c = (1.0, 2.0) as bfloat16; hadd2(pack(f, f), c) with f = 3: low = 3 + 1 = 4, high = 3 + 2 = 5, read straight from the call
    let src = "void k(const __nv_bfloat162* y, float* o, float f) { __nv_bfloat162 c = y[0]; o[0] = __low2float(__hadd2(__floats2bfloat162_rn(f, f), c)); o[1] = __high2float(__hadd2(__halves2bfloat162(__high2bfloat16(c), __low2bfloat16(c)), c)); }";
    let kernel = lift(src).expect("lifts");
    let mut args = [
        buf(K::Bf16, 2, u16le(&[0x3F80, 0x4000])),
        buf(K::F32, 2, vec![0; 8]),
        KernelArg::Float(3.0),
    ];
    run_launch(&kernel, &mut args).expect("runs");
    // the second lane: pack(high, low) = (2, 1); high = 1 + 2 = 3
    assert_eq!(bytes_of(&args[1]), f32le(&[4.0, 3.0]));
}

#[test]
fn a_result_into_a_vector_of_another_lane_count_or_type_declines_by_name() {
    let l = |ty: &str| {
        lift(&format!(
            "void k(const __half2* x, float* o) {{ __half2 a = x[0]; {ty} r = __hadd2(a, a); o[0] = 1.0f; }}"
        ))
    };
    for ty in ["half4", "float2", "int2"] {
        let e = l(ty).expect_err(ty);
        assert!(
            e.contains("neither `make_<type>(...)` nor a vector local"),
            "{ty}: {e}"
        );
    }
    assert!(l("__half2").is_ok());
}
