// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`__hfma` and `__hfma2`**: `a * b + c` with one rounding to nearest even at the 16-bit type. Each tie case has an exact
//! result just below a halfway point that an f32 fma followed by a narrowing would round the other way.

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

/// Runs `body` over `o[0..2]` and the float parameters `a`, `b`, `c`.
fn run(body: &str, abc: [f64; 3]) -> Vec<f32> {
    let src = format!("void k(float* o, float a, float b, float c) {{ {body} }}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    let k = lift_kernel_in(&C, &src, "k", &ctx).unwrap_or_else(|e| panic!("{body}: {e}"));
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

#[test]
fn hfma_rounds_once_at_half() {
    let body = "half x = __float2half(a), y = __float2half(b), z = __float2half(c); o[0] = __half2float(__hfma(x, y, z));";
    let tie = [3.0, 1.0 + 2f64.powi(-10), -(2f64.powi(-24))];
    assert_eq!(run(body, tie)[0], 3.0 + 2f32.powi(-9));
    assert_eq!(run(body, [3.0, 2.0, 0.5])[0], 6.5);
}

#[test]
fn hfma2_rounds_each_lane_once_at_half() {
    let body = "__half2 x = __floats2half2_rn(a, a), y = __floats2half2_rn(b, 1.0f), z = __floats2half2_rn(c, 0.5f); \
                __half2 r = __hfma2(x, y, z); o[0] = __low2float(r); o[1] = __high2float(r);";
    let tie = [3.0, 1.0 + 2f64.powi(-10), -(2f64.powi(-24))];
    assert_eq!(run(body, tie), [3.0 + 2f32.powi(-9), 3.5]);
}

#[test]
fn hfma_and_hfma2_round_once_at_bfloat16() {
    let tie = [3.0, 1.0 + 2f64.powi(-7), -(2f64.powi(-30))];
    let want = 3.0 + 2f32.powi(-6);
    let scalar = "__nv_bfloat16 x = __float2bfloat16(a), y = __float2bfloat16(b), z = __float2bfloat16(c); \
                  o[0] = __bfloat162float(__hfma(x, y, z));";
    assert_eq!(run(scalar, tie)[0], want);
    let packed = "__nv_bfloat162 x = __floats2bfloat162_rn(a, a), y = __floats2bfloat162_rn(b, b), z = __floats2bfloat162_rn(c, c); \
                  __nv_bfloat162 r = __hfma2(x, y, z); o[0] = __low2float(r); o[1] = __high2float(r);";
    assert_eq!(run(packed, tie), [want, want]);
}
