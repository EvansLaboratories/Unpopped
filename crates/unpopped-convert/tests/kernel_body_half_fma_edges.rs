// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__hfma` and `__hfma2` edges** that `kernel_body_half_fma.rs` does not reach: the refusals (a float argument, two different
//! 16-bit types, the wrong argument count) and `__hfma2` read straight through a lane accessor, where the lane type comes from the call's
//! first argument.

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

fn source(body: &str) -> String {
    format!("void k(float* o, float a, float b, float c) {{ {body} }}")
}

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    lift_kernel_in(&C, &source(body), "k", &ctx).map_err(|e| e.to_string())
}

fn run(body: &str, abc: [f64; 3]) -> Vec<f32> {
    let k = lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    let out = TypedBuffer::new(K::F32, vec![2], vec![1], vec![0; 8]);
    let mut args = [
        KernelArg::Buffer(out),
        KernelArg::Float(abc[0]),
        KernelArg::Float(abc[1]),
        KernelArg::Float(abc[2]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    o.bytes
        .chunks(4)
        .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

fn refused(body: &str) -> String {
    match lift(body) {
        Ok(_) => panic!("`{body}` lifted, a refusal was expected"),
        Err(e) => e,
    }
}

const DECLS: &str = "half x = __float2half(a), z = __float2half(c); \
                     __nv_bfloat16 y = __float2bfloat16(b); ";

#[test]
fn hfma_of_a_float_is_refused_and_names_the_two_types_it_takes() {
    let e = refused("o[0] = __half2float(__hfma(a, b, c));");
    assert!(e.contains("takes a half or bfloat16"), "{e}");
}

#[test]
fn hfma_of_two_different_16_bit_types_is_refused_wherever_the_odd_one_is() {
    for args in ["x, y, z", "x, z, y", "y, x, z"] {
        let e = refused(&format!("{DECLS}o[0] = __half2float(__hfma({args}));"));
        assert!(e.contains("two different half types"), "{args}: {e}");
    }
}

#[test]
fn hfma_with_the_wrong_number_of_arguments_is_refused() {
    let two = refused("half x = __float2half(a); o[0] = __half2float(__hfma(x, x));");
    assert!(two.contains("2 argument"), "{two}");
    let four = refused("half x = __float2half(a); o[0] = __half2float(__hfma(x, x, x, x));");
    assert!(four.contains("4 argument"), "{four}");
}

#[test]
fn hfma2_with_the_wrong_number_of_arguments_is_refused() {
    let decl = "__half2 x = __floats2half2_rn(a, a); ";
    let two = refused(&format!(
        "{decl}__half2 r = __hfma2(x, x); o[0] = __low2float(r);"
    ));
    assert!(two.contains("other than three"), "{two}");
    let four = refused(&format!(
        "{decl}__half2 r = __hfma2(x, x, x, x); o[0] = __low2float(r);"
    ));
    assert!(four.contains("other than three"), "{four}");
}

#[test]
fn hfma2_read_straight_through_a_lane_accessor_keeps_its_lane_type() {
    let tie = [3.0, 1.0 + 2f64.powi(-7), -(2f64.powi(-30))];
    let want = 3.0 + 2f32.powi(-6);
    let body = "__nv_bfloat162 x = __floats2bfloat162_rn(a, a), y = __floats2bfloat162_rn(b, b), z = __floats2bfloat162_rn(c, c); \
                o[0] = __low2float(__hfma2(x, y, z)); o[1] = __high2float(__hfma2(x, y, z));";
    assert_eq!(run(body, tie), [want, want]);
}
