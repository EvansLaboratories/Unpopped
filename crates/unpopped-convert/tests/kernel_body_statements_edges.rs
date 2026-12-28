// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statement edges (U19): assignments, increments and constant conditions.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn context() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn lift(src: &str, ctx: &LiftContext) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_in(&C, src, "k", ctx)
}

/// The first `count` elements of `out` after the run; all start at 9.
fn run(src: &str, count: i64) -> Vec<f64> {
    let k = lift(src, &context()).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let start = vec![9.0; count as usize];
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[count], &start))];
    run_launch(&k, &mut args).expect("runs");
    match &args[0] {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

fn declines(src: &str, words: &str) {
    let message = lift(src, &context()).expect_err(src).to_string();
    assert!(message.contains(words), "{src}: {message}");
}

#[test]
fn a_kernel_returns_no_value() {
    declines("void k(float* out) { return 1; }", "`return` with a value");
}

#[test]
fn a_chained_assignment_converts_at_each_target() {
    let src =
        "void k(float* out) { float b = 0.0f; int a = 0; a = b = 2.75f; out[0] = a; out[1] = b; }";
    assert_eq!(run(src, 2), [2.0, 2.75]);
    let src =
        "void k(float* out) { int b = 0; float a = 0.0f; a = b = 2.75f; out[0] = a; out[1] = b; }";
    assert_eq!(run(src, 2), [2.0, 2.0]);
}

#[test]
fn a_vector_is_not_stored_through_a_target_that_writes() {
    declines(
        "void k(float4* out) { int i = 0; out[i++] = make_float4(1.0f, 2.0f, 3.0f, 4.0f); }",
        "side effect",
    );
}

#[test]
fn a_scalar_parameter_is_not_assigned() {
    declines(
        "void k(float* out, int n) { n = 3; out[0] = n; }",
        "an assignment to the parameter `n`",
    );
}

#[test]
fn a_pointer_local_steps_down_as_well_as_up() {
    let src = "void k(float* out) { float* p = out + 2; p--; *p = 1.0f; p++; p++; *p = 3.0f; }";
    assert_eq!(run(src, 4), [9.0, 1.0, 9.0, 3.0]);
}

#[test]
fn a_narrow_integer_local_is_incremented_and_wraps() {
    let src = "void k(float* out) { unsigned char c = 255; c++; short s = 5; s--; out[0] = c; out[1] = s; }";
    assert_eq!(run(src, 2), [0.0, 4.0]);
}

#[test]
fn a_decided_left_side_leaves_the_right_side_out() {
    let dead = "{ out[0] = nothing_defines_this(); }";
    let src = format!("void k(float* out, int n) {{ if constexpr (false && n > 0) {dead} }}");
    lift(&src, &context()).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let src = format!(
        "void k(float* out, int n) {{ if constexpr (true || n > 0) {{ out[0] = 1.0f; }} else {dead} }}"
    );
    lift(&src, &context()).unwrap_or_else(|e| panic!("{src}: {e:?}"));
}

#[test]
fn a_call_with_a_loop_does_not_choose_the_arm_at_lift() {
    let src = "constexpr int three() { int c = 0; for (int i = 0; i < 3; ++i) { c++; } return c; } \
        void k(float* out) { if constexpr (three() == 3) { out[0] = 1.0f; } else { out[0] = 2.0f; } }";
    assert_eq!(run(src, 1), [1.0]);
}
