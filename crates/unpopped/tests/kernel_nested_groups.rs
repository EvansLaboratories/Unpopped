// SPDX-License-Identifier: MIT OR Apache-2.0
//! Nested aggregate locals (ROADMAP U52, Slang union row 36, part): a struct whose field is itself an aggregate.

use unpopped::kernel::{
    Block, GroupField, GroupKind, KernelError, KernelFn, LocalDecl, LocalGroup, check_kernel,
};
use unpopped_vocab::ElementKind::{self, F32, U8, U32};

/// The reason `check_kernel` gives for a group of `kind` over locals of `types` (`None` when it accepts).
fn why(kind: GroupKind, types: &[ElementKind]) -> Option<&'static str> {
    let locals = types.iter().map(|t| LocalDecl::scalar(*t)).collect();
    let all = (0..types.len() as u32).collect();
    let k = KernelFn::new("g", F32, vec![], locals, Block(vec![]))
        .with_group(LocalGroup::new("g", kind, all));
    match check_kernel(&k) {
        Ok(()) => None,
        Err(KernelError::LocalGroup { why, .. }) => Some(why),
        Err(e) => panic!("another refusal: {e:?}"),
    }
}

fn nested(fields: Vec<GroupField>) -> GroupKind {
    GroupKind::Nested { fields }
}

/// `{ id: scalar, maybe: Optional }`
fn outer(optional_locals: u32) -> GroupKind {
    nested(vec![
        GroupField::scalar("id"),
        GroupField::aggregate("maybe", GroupKind::Optional, optional_locals),
    ])
}

#[test]
fn a_struct_holds_an_aggregate_field() {
    assert_eq!(why(outer(2), &[U32, U8, F32]), None);
    let deeper = nested(vec![GroupField::aggregate("in", outer(2), 3)]);
    assert_eq!(why(deeper, &[U32, U8, F32]), None);
}

#[test]
fn the_inner_kind_is_checked_on_its_own_locals() {
    // the optional starts at the second local, so that one must be the U8 flag
    assert!(why(outer(2), &[U8, U32, F32]).is_some_and(|w| w.contains("U8")));
}

#[test]
fn the_fields_cover_the_locals_exactly() {
    assert!(why(outer(2), &[U32, U8]).is_some_and(|w| w.contains("more locals")));
    assert!(why(outer(2), &[U32, U8, F32, F32]).is_some_and(|w| w.contains("no field covers")));
}

#[test]
fn names_and_depth_are_bounded() {
    assert!(why(nested(vec![]), &[]).is_some());
    let twice = nested(vec![GroupField::scalar("a"), GroupField::scalar("a")]);
    assert!(why(twice, &[F32, F32]).is_some_and(|w| w.contains("repeated")));
    let wrap = |k, _| nested(vec![GroupField::aggregate("f", k, 1)]);
    let leaf = nested(vec![GroupField::scalar("x")]);
    let ok = (1..16).fold(leaf.clone(), wrap);
    assert_eq!(why(ok, &[F32]), None, "16 levels, the control");
    let over = (1..17).fold(leaf, wrap);
    assert!(why(over, &[F32]).is_some_and(|w| w.contains("deeper")));
}
