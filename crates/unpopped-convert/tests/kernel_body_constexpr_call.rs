// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A condition that calls a `constexpr` function** (U90 continued, CuTe 64): the source's own constants, through a call,
//! choose the arm. Oracle runs.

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

fn written(src: &str) -> f32 {
    let k = lift(src, &context()).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[9.0]))];
    run_launch(&k, &mut args).expect("runs");
    match &args[0] {
        KernelArg::Buffer(b) => b.to_f64_vec()[0] as f32,
        other => panic!("not a buffer: {other:?}"),
    }
}

const NOT_LIFTABLE: &str = "{ out[0] = nothing_defines_this(); }";

#[test]
fn a_constexpr_function_of_constants_chooses_the_arm() {
    for (cond, taken) in [
        ("is_big(N)", true),
        ("is_big(2)", false),
        ("!is_big(N)", false),
        ("is_big(N) && twice(N) == 8", true),
    ] {
        let one = "{ out[0] = 1.0f; }";
        let (then, els) = if taken {
            (one, NOT_LIFTABLE)
        } else {
            (NOT_LIFTABLE, one)
        };
        let src = format!(
            "constexpr int N = 4; constexpr bool is_big(int x) {{ return x > 3; }} \
             constexpr int twice(int x) {{ return x * 2; }} \
             void k(float* out) {{ if constexpr ({cond}) {then} else {els} }}"
        );
        assert_eq!(written(&src), 1.0, "{cond}");
    }
}

#[test]
fn a_call_with_a_run_time_argument_keeps_both_arms() {
    let src = format!(
        "constexpr bool is_big(int x) {{ return x > 3; }} \
         void k(float* out, int n) {{ if constexpr (is_big(n)) {NOT_LIFTABLE} }}"
    );
    assert!(lift(&src, &context()).is_err());
}

#[test]
fn a_context_that_supplies_values_keeps_both_arms() {
    let src = format!(
        "constexpr bool no(int x) {{ return x > 3; }} \
         void k(float* out) {{ if constexpr (no(1)) {NOT_LIFTABLE} }}"
    );
    for ctx in [context().with_define("A", 1), context().with_const("B", 1)] {
        assert!(lift(&src, &ctx).is_err());
    }
}

#[test]
fn a_function_with_early_returns_and_a_local_decides_too() {
    let src = "constexpr int pick(int x) { int y = x * 2; if (y > 6) { return 1; } return 0; } \
        void k(float* out) { if constexpr (pick(4) == 1) { out[0] = 7.0f; } else { out[0] = nothing_defines_this(); } }";
    assert_eq!(written(src), 7.0);
    let src = "constexpr int pick(int x) { int y = x * 2; if (y > 6) { return 1; } return 0; } \
        void k(float* out) { if constexpr (pick(2) == 1) { out[0] = nothing_defines_this(); } else { out[0] = 5.0f; } }";
    assert_eq!(written(src), 5.0);
}
