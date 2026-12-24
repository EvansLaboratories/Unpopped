// SPDX-License-Identifier: MIT OR Apache-2.0
//! The two-bit integers `i2` and `u2` (KISS-CLASSIFY-6.1-0023): packing order, extension and token facts.

use unpopped_vocab::{
    ElementKind, KernelDtype, S2, U2, dtype_numeric_kind, dtype_storage_bits, dtype_token,
};

#[test]
fn element_zero_is_in_the_two_low_bits() {
    assert_eq!(U2::pack([1, 0, 0, 0]).0, 0x01);
    assert_eq!(U2::pack([0, 0, 0, 1]).0, 0x40);
    assert_eq!(U2::pack([0, 1, 2, 3]).0, 0xE4);
    assert_eq!(U2(0x1B).unpack(), [3, 2, 1, 0]);
}

#[test]
fn a_signed_element_is_sign_extended() {
    assert_eq!(S2(0xE4).unpack(), [0, 1, -2, -1]);
    assert_eq!(S2::pack([-2, 1, 0, -1]).0, 0xC6);
}

#[test]
fn the_tokens_widths_and_kinds() {
    for (kind, token, numeric) in [(S2::KIND, "i2", "int"), (U2::KIND, "u2", "uint")] {
        assert_eq!(dtype_token(kind), token);
        assert_eq!(dtype_storage_bits(kind), 2);
        assert_eq!(dtype_numeric_kind(kind), numeric);
    }
    // appended after the 4-bit kinds' successors: the ordinals of the earlier kinds do not move (`S1Z4M11` follows)
    assert_eq!(
        ElementKind::ALL[ElementKind::ALL.len() - 3..ElementKind::ALL.len() - 1],
        [ElementKind::I2, ElementKind::U2]
    );
}
