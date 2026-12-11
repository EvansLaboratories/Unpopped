// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `volatile` qualifier declines by name. It was dropped, so the access lifted as a plain one that a backend may remove or
//! merge. The control for each form is the same source without the word, which lifts.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<(), KernelLiftError> {
    lift_kernel_launched(&C, src, "k", LaunchShape::new([4, 1, 1], [1, 1, 1])).map(|_| ())
}

#[test]
fn every_place_a_volatile_qualifier_can_stand_declines_and_lifts_without_it() {
    for src in [
        "void k(float* out, volatile float* p) { out[0] = p[0]; }",
        "void k(float* out, const volatile float* p) { out[0] = p[0]; }",
        "void k(volatile float* out) { out[0] = 1.0f; }",
        "void k(float* out) { volatile float* q = out; q[0] = 1.0f; }",
        "void k(float* out) { float v = *(volatile float*)out; out[1] = v; }",
        "float first(volatile float* p) { return p[0]; } void k(float* out) { out[1] = first(out); }",
        "typedef volatile float vfloat; void k(float* out) { vfloat* q = out; q[0] = 1.0f; }",
    ] {
        let r = lift(src);
        assert!(
            matches!(&r, Err(KernelLiftError::NotYetLifted { construct, .. }) if construct.contains("`volatile`")),
            "{src}: {r:?}"
        );
        let plain = src.replace("volatile ", "");
        assert_eq!(
            lift(&plain).map_err(|e| format!("{e:?}")),
            Ok(()),
            "{plain}"
        );
    }
}

#[test]
fn a_volatile_in_a_function_the_kernel_never_calls_is_not_its_own() {
    let src =
        "void other(volatile float* p) { p[0] = 1.0f; } void k(float* out) { out[0] = 1.0f; }";
    assert_eq!(lift(src).map_err(|e| format!("{e:?}")), Ok(()));
}
