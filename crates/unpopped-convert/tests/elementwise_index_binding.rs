// SPDX-License-Identifier: MIT OR Apache-2.0
//! An elementwise lift reads its subscript as the work-item's position in the whole dispatch. An index bound only from an id that is
//! local to a work-group or thread block names a position inside the group, so it declines by name; an index bound from the global
//! id, or from a block id combined with a thread id, lifts. Each refusal sits beside an accepted control.

use unpopped::lift::LiftError;
use unpopped_convert::{Frontend, lift_elementwise};
use unpopped_vocab::ElementKind;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(init: &str) -> Result<(), LiftError> {
    let src =
        format!("void k(float* out, const float* in0) {{ size_t i = {init}; out[i] = in0[i]; }}");
    lift_elementwise(&C, &src, "k", &[ElementKind::F32]).map(|_| ())
}

#[test]
fn an_index_bound_from_a_global_id_lifts() {
    assert_eq!(lift("get_global_id(0)"), Ok(()));
    assert_eq!(lift("blockIdx.x * blockDim.x + threadIdx.x"), Ok(()));
    assert_eq!(
        lift("get_group_id(0) * get_local_size(0) + get_local_id(0)"),
        Ok(())
    );
}

#[test]
fn an_index_bound_only_from_a_local_id_declines_by_name() {
    for init in ["get_local_id(0)", "threadIdx.x", "get_local_linear_id()"] {
        let r = lift(init);
        assert!(
            matches!(&r, Err(LiftError::Unrecognized(m)) if m.contains("work-group-local id")),
            "{init}: {r:?}"
        );
    }
}
