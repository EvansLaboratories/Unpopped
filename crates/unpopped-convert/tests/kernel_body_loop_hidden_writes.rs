// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A counted loop whose bound the body changes out of sight** (`unpopped_convert`): through a lambda, a method or a function.
//! A `For` reads the bound once and C reads it every pass, so none of these may lift as one.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRELUDE: &str = "namespace ns { void dec(int& x) { x--; } } \
struct S { int n; void d() { n--; } int get() { n--; return n; } };";

fn lifts(body: &str) -> Result<(), KernelLiftError> {
    lift_kernel_in(
        &C,
        &format!("{PRELUDE}\nvoid k(int* out, const float* in) {{ {body} }}"),
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .map(|_| ())
}

#[test]
fn a_bound_changed_out_of_sight_declines() {
    for body in [
        "int n = 3; auto f = [&]() { n--; }; for (int i = 0; i < n; i++) { f(); } out[0] = n;",
        "int n = 3; auto f = [&](int k) { n -= k; }; for (int i = 0; i < n; i++) { f(1); } out[0] = n;",
        "int n = 3; auto g = [&]() { n--; }; auto f = [&]() { g(); }; for (int i = 0; i < n; i++) { f(); } out[0] = n;",
        "S s; s.n = 3; auto f = [&]() { s.n--; }; for (int i = 0; i < s.n; i++) { f(); } out[0] = s.n;",
        "S s; s.n = 3; for (int i = 0; i < s.n; i++) { s.d(); } out[0] = s.n;",
        "S s; s.n = 3; int c = 0; for (int i = 0; i < s.n; i++) { c += s.get(); } out[0] = c;",
        "int n = 3; for (int i = 0; i < n; i++) { ns::dec(n); } out[0] = n;",
        // the same through the step
        "int n = 1; auto f = [&]() { n += 2; }; for (int i = 0; i < 9; i += n) { f(); } out[0] = n;",
    ] {
        assert!(
            matches!(lifts(body), Err(KernelLiftError::NotYetLifted { .. })),
            "{body}: {:?}",
            lifts(body)
        );
    }
}

#[test]
fn a_bound_the_body_leaves_alone_still_lifts() {
    for body in [
        "int n = 3; int c = 0; auto f = [&]() { c++; }; for (int i = 0; i < n; i++) { f(); } out[0] = c;",
        "S s; s.n = 3; S t; t.n = 0; for (int i = 0; i < s.n; i++) { t.d(); } out[0] = t.n;",
    ] {
        lifts(body).unwrap_or_else(|e| panic!("{body}: {e:?}"));
    }
}
