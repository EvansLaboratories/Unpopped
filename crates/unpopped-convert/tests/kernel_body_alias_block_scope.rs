// SPDX-License-Identifier: MIT OR Apache-2.0
//! A type alias declared in a block is in scope to the end of that block, as in C++; it neither changes a name used after the block nor
//! one used by the caller after an inlined call. Oracle values, with the outer meaning as the accepted control.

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

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, n: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[n as i64], &vec![0.0; n])),
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

#[test]
fn a_block_alias_does_not_change_the_name_after_the_block() {
    let k = lift(
        "typedef float X;\n\
         void k(float* out, const float* in) { { using X = int; X a = 7; out[0] = (float)a; } X b = 2.5f; out[1] = b; }",
    )
    .expect("lifts");
    // outside the block X is `float` again: 2.5, not 2
    assert_eq!(run(&k, 2), vec![7.0, 2.5]);
}

#[test]
fn an_alias_inside_an_inlined_callee_does_not_reach_the_caller() {
    let k = lift(
        "typedef float X;\n\
         void helper(float* o) { using X = int; X a = 7; o[0] = (float)a; }\n\
         void k(float* out, const float* in) { helper(out); X b = 2.5f; out[1] = b; }",
    )
    .expect("lifts");
    assert_eq!(run(&k, 2), vec![7.0, 2.5]);
}

#[test]
fn a_block_alias_named_like_a_deduced_parameter_does_not_outlive_the_call() {
    // `half` deduces `T`; the caller's block alias `T` is `int`, and after the block (and the call) `T` is `float` again
    let k = lift(
        "typedef float T;\n\
         template <typename T> T half(T v) { return v / 2; }\n\
         void k(float* out, const float* in) { { using T = int; T a = 7; out[0] = (float)a; } out[1] = half(5.0f); T c = 2.5f; out[2] = c; }",
    )
    .expect("lifts");
    assert_eq!(run(&k, 3), vec![7.0, 2.5, 2.5]);
}
