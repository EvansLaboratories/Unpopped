// SPDX-License-Identifier: MIT OR Apache-2.0
//! A frontend that names its target reports the tuning a kernel's source states in `Lifted::hints` (ROADMAP I1). The hints are
//! advisory: the op is identical with and without a target, and a frontend that names none reports none.

use unpopped::lift::{HintKind, Origin};
use unpopped_convert::{Frontend, lift_elementwise, lift_elementwise_multi};
use unpopped_vocab::{ElementKind, TargetId};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const PLAIN: Frontend = Frontend::new("c", "__global__", &[], "out", "in", parse);

fn target() -> TargetId {
    TargetId::parse("cuda:sm80").expect("a valid token")
}

const TUNED: &str = "__global__ void k(const float* in0, float* out, long long n) {\n\
                     #pragma unroll 4\n\
                     out[i] = in0[i] * 2.0f;\n}";
const UNTUNED: &str = "__global__ void k(const float* in0, float* out, long long n) {\n\
                       out[i] = in0[i] * 2.0f;\n}";

#[test]
fn a_frontend_with_a_target_reports_the_unroll_its_source_states() {
    let fe = PLAIN.with_hint_target(target());
    let lifted = lift_elementwise(&fe, TUNED, "k", &[ElementKind::F32]).expect("lifts");
    let kinds: Vec<_> = lifted.hints.iter().map(|h| h.kind.clone()).collect();
    assert_eq!(kinds, vec![HintKind::Unroll(4)]);
    assert_eq!(lifted.hints[0].observed_for, target());
    assert!(matches!(lifted.hints[0].origin, Origin::InHouse));
}

#[test]
fn hints_never_change_the_op() {
    let fe = PLAIN.with_hint_target(target());
    let with = lift_elementwise(&fe, TUNED, "k", &[ElementKind::F32]).expect("lifts");
    let without = lift_elementwise(&PLAIN, TUNED, "k", &[ElementKind::F32]).expect("lifts");
    assert_eq!(with.op, without.op, "the same op with and without a target");
    assert_eq!(with.n_inputs, without.n_inputs);
    assert!(
        without.hints.is_empty(),
        "no target, no hints (the control)"
    );
}

#[test]
fn a_source_that_states_no_tuning_reports_none_even_with_a_target() {
    let fe = PLAIN.with_hint_target(target());
    let lifted = lift_elementwise(&fe, UNTUNED, "k", &[ElementKind::F32]).expect("lifts");
    assert!(lifted.hints.is_empty());
}

#[test]
fn the_multi_output_lift_reports_them_too() {
    let src = "__global__ void k(const float* in0, float* out0, float* out1, long long n) {\n\
               #pragma unroll 8\n\
               out0[i] = in0[i];\n out1[i] = in0[i] * 2.0f;\n}";
    let fe = Frontend::new("c", "__global__", &[], "out", "in", parse).with_hint_target(target());
    let lifted =
        lift_elementwise_multi(&fe, src, "k", &[ElementKind::F32], &[None, None]).expect("lifts");
    assert_eq!(lifted.hints.len(), 1);
    assert_eq!(lifted.hints[0].kind, HintKind::Unroll(8));
}
