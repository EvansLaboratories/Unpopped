// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__nv_cvt_fp8_to_halfraw` in the forms around it, and the lane type of a `__nv_bfloat162` element, probed** (#861, #863).
//! The widening is exact, so what these tests pin is the TYPE the lifted value carries (a half: its bits are the half's bits)
//! and what declines by name, since no value of an E4M3 byte can tell a half from a float it converts to without loss.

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

fn buf(t: K, n: i64, bytes: Vec<u8>) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(t, vec![n], vec![1], bytes))
}

fn bytes_of(a: &KernelArg) -> Vec<u8> {
    let KernelArg::Buffer(b) = a else {
        panic!("a buffer")
    };
    b.bytes.clone()
}

/// What `body` writes to `y[0]` (a `__half` buffer) when `x[0]` is the byte `b`.
fn widen(body: &str, b: u8) -> Result<Vec<u8>, String> {
    let src = format!("void k(unsigned char* x, __half* y) {{ {body} }}");
    let k = lift(&src)?;
    let mut args = [buf(K::U8, 1, vec![b]), buf(K::F16, 1, vec![0xEE; 2])];
    run_launch(&k, &mut args).map_err(|e| format!("{e:?}"))?;
    Ok(bytes_of(&args[1]))
}

const STORE: &str = "y[0] = __half(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3));";

#[test]
fn a_widened_byte_stores_the_halfs_own_bits() {
    // 0x38 is 1.0 in E4M3 and 0x3C00 in half; 0xB8 is -1.0; 0x7E is 448.0 (0x5F00)
    for (b, half) in [
        (0x38u8, 0x3C00u16),
        (0xB8, 0xBC00),
        (0x7E, 0x5F00),
        (0x00, 0),
    ] {
        assert_eq!(
            widen(STORE, b).expect("lifts"),
            half.to_le_bytes(),
            "{b:#x}"
        );
    }
}

#[test]
fn a_widened_byte_is_a_half_wherever_a_half_is_taken() {
    // a half-typed use needs the half type: the lane of a half2 built from the widened value and itself
    let both = "__half2 h = __halves2half2(__half(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3)), __half(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3))); y[0] = __low2half(h);";
    assert_eq!(widen(both, 0x38).expect("lifts"), 0x3C00u16.to_le_bytes());
}

#[test]
fn the_widening_takes_exactly_a_byte_and_a_format() {
    let three = "y[0] = __half(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3, 0));";
    let why = widen(three, 0x38).expect_err("three arguments");
    assert!(why.contains("argument"), "{why}");
    let one = "y[0] = __half(__nv_cvt_fp8_to_halfraw(x[0]));";
    let why = widen(one, 0x38).expect_err("one argument");
    assert!(why.contains("argument"), "{why}");
    // a signed byte is not the storage byte the intrinsic takes
    let signed = "signed char s = x[0]; y[0] = __half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));";
    let why = widen(signed, 0x38).expect_err("a signed byte");
    assert!(why.contains("it takes a byte"), "{why}");
}

fn lanes(src: &str, c0: i32) -> Result<(f32, i32), String> {
    let k = lift(src)?;
    // two bfloat162 elements: (1.0, 2.0) and (3.0, 4.0)
    let bf = |f: f32| ((f.to_bits() >> 16) as u16).to_le_bytes();
    let p: Vec<u8> = [1.0, 2.0, 3.0, 4.0].into_iter().flat_map(bf).collect();
    let mut args = [
        buf(K::Bf16, 4, p),
        buf(K::I32, 1, c0.to_le_bytes().to_vec()),
        buf(K::F32, 1, vec![0; 4]),
    ];
    run_launch(&k, &mut args).map_err(|e| format!("{e:?}"))?;
    let f = f32::from_le_bytes(bytes_of(&args[2]).try_into().unwrap());
    let c = i32::from_le_bytes(bytes_of(&args[1]).try_into().unwrap());
    Ok((f, c))
}

#[test]
fn a_lane_read_of_a_computed_pointer_evaluates_the_pointer_once() {
    // the pointer is read once for its type and once for the lane: the first read must leave no statement behind, or the
    // atomic in the base would run twice
    let src = "void k(__nv_bfloat162* p, int* c, float* y) { y[0] = __low2float((p + atomicAdd(c, 1))[0]); }";
    let (f, c) = lanes(src, 0).expect("lifts");
    assert_eq!(f, 1.0, "element 0, low lane");
    assert_eq!(c, 1, "one atomicAdd");
    let src = "void k(__nv_bfloat162* p, int* c, float* y) { y[0] = __high2float((p + atomicAdd(c, 1))[0]); }";
    let (f, c) = lanes(src, 1).expect("lifts");
    assert_eq!((f, c), (4.0, 2), "element 1, high lane, one more atomicAdd");
}

#[test]
fn a_lane_read_of_a_one_lane_bfloat16_element_is_not_a_two_lane_read() {
    let src = "void k(__nv_bfloat16* p, int* c, float* y) { y[0] = __low2float(p[0]); }";
    let why = lanes(src, 0).expect_err("a lane of a scalar element");
    assert!(why.contains("not lifted yet"), "{why}");
}

#[test]
fn a_widened_byte_taken_directly_as_a_half_argument_is_a_half() {
    // no `__half(..)` wrapper in between to re-type the value: the half-only intrinsics see the widening itself
    for (body, half) in [
        (
            "y[0] = __hadd(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3), __nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3));",
            0x4000u16,
        ),
        (
            "y[0] = __float2half(__half2float(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3)) * 2.0f);",
            0x4000,
        ),
        (
            "y[0] = __habs(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3));",
            0x3C00,
        ),
    ] {
        assert_eq!(
            widen(body, 0x38).expect("lifts"),
            half.to_le_bytes(),
            "{body}"
        );
    }
    // the sign survives the widening and `__habs` clears it
    let neg = "y[0] = __habs(__nv_cvt_fp8_to_halfraw(x[0], __NV_E4M3));";
    assert_eq!(widen(neg, 0xB8).expect("lifts"), 0x3C00u16.to_le_bytes());
}
