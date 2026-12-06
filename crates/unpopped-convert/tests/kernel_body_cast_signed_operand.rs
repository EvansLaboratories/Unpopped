// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: `(Acc)-1` with `Acc` a type alias** (Baracuda's lp_pool backward kernels). The grammar does not know `Acc` is
//! a type and reads it as the subtraction `(Acc) - 1`; it is the cast of the signed operand. Oracle runs against C's values.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "using Acc = float; using Idx = int;\nvoid k(float* out, const float* in) {{ {body} }}"
    );
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(body: &str, outs: usize) -> Vec<f64> {
    let k = lift(body).expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[2], &[7.9, -2.5])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_signed_operand_after_a_type_alias_is_cast() {
    // the cast takes the signed value: -7.9 truncates to -7, and `+ 10` adds after the cast
    let got = run(
        "out[0] = (Acc)-1; out[1] = (float)((Idx)-in[0]); out[2] = (float)((Idx)+in[1]); \
         out[3] = (Acc)-(in[0] + in[1]); out[4] = (float)((Idx)-in[0] + 10);",
        5,
    );
    assert_eq!(
        got,
        vec![-1.0, -7.0, -2.0, f64::from(-(7.9f32 + -2.5)), 3.0]
    );
}

#[test]
fn a_variable_of_that_name_is_still_a_subtraction() {
    let got = run("float Acc = 10.0f; out[0] = (Acc)-1.0f;", 1);
    assert_eq!(got, vec![9.0]);
}

#[test]
fn a_tighter_operator_after_the_signed_operand_applies_after_the_cast() {
    // C reads `((Idx)-in[0]) * 2`: -7 * 2, not (Idx)(-15.8)
    let got = run(
        "out[0] = (float)((Idx)-in[0] * 2); out[1] = (float)((Idx)-1 * 2);",
        2,
    );
    assert_eq!(got, vec![-14.0, -2.0]);
}
