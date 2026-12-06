// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`isinf`/`isfinite`/`isnan` of an operand that is not the kernel's compute type** (`isfinite((double)x)` in a `float` kernel,
//! Baracuda's lp_pool backward). The compared constant has the operand's type. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

#[test]
fn a_double_operand_in_a_float_kernel_classifies_as_c_does() {
    let src = "void k(float* out, const float* in) { for (int i = 0; i < 4; ++i) { double x = (double)in[i]; \
        out[3 * i] = (float)isfinite(x); out[3 * i + 1] = (float)isinf(x); out[3 * i + 2] = (float)isnan(x); } }";
    let k = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("lifts (was a type mismatch)");
    let inputs = [1.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[12], &[9.0; 12])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[4], &inputs)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    let want: Vec<f64> = inputs
        .iter()
        .flat_map(|v| [v.is_finite(), v.is_infinite(), v.is_nan()])
        .map(|b| f64::from(u8::from(b)))
        .collect();
    assert_eq!(o.to_f64_vec(), want);
}
