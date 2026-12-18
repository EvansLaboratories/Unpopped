// SPDX-License-Identifier: MIT OR Apache-2.0
//! A reduction given only its operands declines when an input axis of extent 1 makes the
//! reduced set unrecoverable; a determined descriptor and the declared-axes entry still key.

use unpopped_vocab::{
    ArchSku, AxisMask, DeriveDecline, ElementKind, OpCategory, OperandDesc, try_structure_key,
    try_structure_key_token,
};

fn od(shape: &[i64], strides: &[i64]) -> OperandDesc {
    OperandDesc::new(shape.len(), shape, strides, ElementKind::F32, 256)
}

fn keyed(input: &[i64], output: &[i64]) -> Result<AxisMask, DeriveDecline> {
    let strides =
        |s: &[i64]| -> Vec<i64> { (0..s.len()).map(|d| s[d + 1..].iter().product()).collect() };
    let ops = [od(input, &strides(input)), od(output, &strides(output))];
    try_structure_key(OpCategory::Reduction, &ops, ArchSku::Sm89).map(|k| k.reduce_axes)
}

#[test]
fn a_unit_input_axis_makes_the_reduced_set_ambiguous() {
    for (input, output) in [
        (&[1, 8][..], &[1, 1][..]),
        (&[4, 1][..], &[4, 1][..]),
        (&[1][..], &[1][..]),
        (&[4, 1, 8][..], &[4, 1, 1][..]),
    ] {
        assert_eq!(
            keyed(input, output),
            Err(DeriveDecline::AmbiguousReduction),
            "{input:?}"
        );
    }
}

#[test]
fn a_determined_descriptor_still_keys() {
    assert_eq!(keyed(&[4, 8], &[4, 1]), Ok(AxisMask(0b10)));
    assert_eq!(keyed(&[4, 8], &[1, 8]), Ok(AxisMask(0b01)));
    assert_eq!(keyed(&[8], &[1]), Ok(AxisMask(0b1)));
}

#[test]
fn the_decline_is_only_for_a_reduction() {
    let ops = [od(&[1, 8], &[8, 1]), od(&[1, 8], &[8, 1])];
    assert!(try_structure_key_token(OpCategory::UnaryElementwise, &ops, ArchSku::Sm89).is_ok());
}

#[test]
fn the_decline_is_named() {
    assert_eq!(
        DeriveDecline::AmbiguousReduction.wire_name(),
        "AmbiguousReduction"
    );
}
