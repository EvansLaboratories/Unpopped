// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`if constexpr` over the source's own constants** (U90): only the taken arm is lifted. Oracle runs.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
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

/// What the lifted kernel leaves in `out[0]`, which starts at 9.
fn written(src: &str) -> f32 {
    let k = lift(src, &context()).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    assert!(
        !k.body.0.iter().any(|s| matches!(s, Stmt::If { .. })),
        "{src}: the `if` is still there"
    );
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
    run_launch(&k, &mut args).expect("runs");
    match &args[0] {
        KernelArg::Buffer(b) => b.to_f64_vec()[0] as f32,
        other => panic!("not a buffer: {other:?}"),
    }
}

/// An arm with a call nothing defines, which the walker cannot lift.
const NOT_LIFTABLE: &str = "{ out[0] = nothing_defines_this(); }";

#[test]
fn only_the_taken_arm_is_lifted() {
    for (condition, taken) in [
        ("N > 2", true),
        ("N == 3", false),
        ("N > 2 && !(N > 8)", true),
        ("sizeof(int) == 8", false),
    ] {
        let one = "{ out[0] = 1.0f; }";
        let (then, els) = if taken {
            (one, NOT_LIFTABLE)
        } else {
            (NOT_LIFTABLE, one)
        };
        let src = format!(
            "constexpr int N = 4; void k(float* out) {{ if constexpr ({condition}) {then} else {els} }}"
        );
        assert_eq!(written(&src), 1.0, "{condition}");
    }
}

#[test]
fn a_false_condition_with_no_else_lifts_nothing() {
    let src = format!("void k(float* out) {{ if constexpr (1 > 2) {NOT_LIFTABLE} }}");
    assert_eq!(written(&src), 9.0);
}

#[test]
fn a_constant_local_and_a_chain_choose_too() {
    let src = "void k(float* out) { const int n = 3; \
        if constexpr (n == 1) { out[0] = 1.0f; } \
        else if constexpr (n == 3) { out[0] = 3.0f; } \
        else { out[0] = 5.0f; } }";
    assert_eq!(written(src), 3.0);
}

#[test]
fn an_arm_may_declare_a_name_the_kernel_declares_again() {
    let src = "void k(float* out) { if constexpr (true) { float v = 2.0f; out[0] = v; } \
        float v = out[0] + 1.0f; out[0] = v; }";
    assert_eq!(written(src), 3.0);
}

#[test]
fn a_plain_if_keeps_both_arms() {
    let src = format!("void k(float* out) {{ if (1 > 2) {NOT_LIFTABLE} }}");
    assert!(lift(&src, &context()).is_err());
}

#[test]
fn a_context_that_supplies_values_keeps_both_arms() {
    let src = format!("void k(float* out) {{ if constexpr (1 > 2) {NOT_LIFTABLE} }}");
    for ctx in [context().with_define("A", 1), context().with_const("B", 1)] {
        assert!(lift(&src, &ctx).is_err());
    }
}

#[test]
fn a_helper_that_returns_from_the_chosen_arm() {
    let src = "float pick() { if constexpr (2 > 1) { return 4.0f; } else { return 6.0f; } } \
        void k(float* out) { out[0] = pick(); }";
    let k = lift(src, &context()).expect("lifts");
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
    run_launch(&k, &mut args).expect("runs");
    match &args[0] {
        KernelArg::Buffer(b) => assert_eq!(b.to_f64_vec(), [4.0]),
        other => panic!("not a buffer: {other:?}"),
    }
}
