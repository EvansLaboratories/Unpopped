// SPDX-License-Identifier: MIT OR Apache-2.0
//! Field 8 of a `structure_key` token has one accepted spelling per reduced set (KISS-CLASSIFY-6.7-0005):
//! `x` and exactly two lowercase hex digits. A sign, a single digit, extra zeros or capitals are
//! other spellings of the same set and decline; and a further K axis of extent 0 declines by name (6.6-0023a).

use unpopped_vocab::{
    ArchSku, AxisRef, CellFacts, ContractionRoles, DeriveDecline, ElementKind, OperandDesc,
    StructureKey, TokenDecline, derive_structure_key_token,
};

fn token(rank: u8, field: &str) -> String {
    let op = vec!["co/00/v4/d16/f/f32"; usize::from(rank)].join(";");
    format!("sk8|rdc|f32|cuda:sm89|ix32|grid|r{rank}|{op}|{field}")
}

#[test]
fn only_the_two_lowercase_digit_spelling_of_a_set_is_accepted() {
    // control: the canonical spelling of {axis 0, axis 1} at rank 4 parses and round-trips
    let ok = token(4, "x03");
    let k = StructureKey::from_token(&ok).expect("x03 accepted");
    assert_eq!(k.to_token(), ok);
    for bad in [
        "x3", "x003", "x+3", "x+03", "xA", "x0A", "x0_3", "X03", " x03", "x03 ",
    ] {
        assert_eq!(
            StructureKey::parse_token(&token(4, bad)).map(|_| ()),
            Err(TokenDecline::Unrecognized),
            "{bad:?} is a second spelling, not the canonical one"
        );
    }
    // the lowercase letters a to e are accepted digits (masks 10 to 14, every axis within rank 4)
    for letter in ['a', 'b', 'c', 'd', 'e'] {
        let t = token(4, &format!("x0{letter}"));
        let parsed = StructureKey::parse_token(&t);
        assert!(parsed.is_ok(), "{t}: {:?}", parsed.err());
    }
    // `f` is a digit too: x0f (all four axes) gets past the spelling and is declined as the other spelling of "all"
    assert_eq!(
        StructureKey::parse_token(&token(4, "x0f")).map(|_| ()),
        Err(TokenDecline::NonCanonicalReduceField)
    );
}

#[test]
fn a_further_k_axis_of_extent_zero_declines_by_name() {
    let od =
        |shape: &[i64], st: &[i64]| OperandDesc::new(shape.len(), shape, st, ElementKind::F16, 256);
    let ops = [
        od(&[8, 16, 0], &[0, 0, 1]),
        od(&[16, 0, 8], &[0, 8, 1]),
        od(&[8, 8], &[8, 1]),
    ];
    let roles = ContractionRoles::new(AxisRef::new(0, 0), AxisRef::new(1, 2), AxisRef::new(0, 1))
        .with_k_more_axes(&[AxisRef::new(0, 2)]);
    let mut f = CellFacts::new();
    f.contraction_declared = true;
    f.weight_operand = Some(1);
    f.contraction_roles = Some(roles);
    assert_eq!(
        derive_structure_key_token(&ops, &f, ArchSku::Sm89),
        Err(DeriveDecline::ContractionAxisInvalid)
    );
    // control: the same cell with extent 4 derives
    let ok = [
        od(&[8, 16, 4], &[64, 4, 1]),
        od(&[16, 4, 8], &[32, 8, 1]),
        od(&[8, 8], &[8, 1]),
    ];
    assert!(derive_structure_key_token(&ok, &f, ArchSku::Sm89).is_ok());
}

/// A further K axis of extent 1 is a real axis (only extent 0 is refused): the cell with it derives, as it does at extent 4.
#[test]
fn a_further_k_axis_of_extent_one_derives() {
    let od =
        |shape: &[i64], st: &[i64]| OperandDesc::new(shape.len(), shape, st, ElementKind::F16, 256);
    let ops = [
        od(&[8, 16, 1], &[16, 1, 1]),
        od(&[16, 1, 8], &[8, 8, 1]),
        od(&[8, 8], &[8, 1]),
    ];
    let roles = ContractionRoles::new(AxisRef::new(0, 0), AxisRef::new(1, 2), AxisRef::new(0, 1))
        .with_k_more_axes(&[AxisRef::new(0, 2)]);
    let mut f = CellFacts::new();
    f.contraction_declared = true;
    f.weight_operand = Some(1);
    f.contraction_roles = Some(roles);
    assert!(derive_structure_key_token(&ops, &f, ArchSku::Sm89).is_ok());
}
