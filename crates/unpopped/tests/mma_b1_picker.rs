// SPDX-License-Identifier: MIT OR Apache-2.0
//! The 1-bit tile atom is picked by the exact shape and operation, and each atom says which instruction it is: its PTX-style name,
//! its operand shapes and its bit operation. A shape no atom has picks none.

use unpopped::mma::BitOp;
use unpopped::mma_b1::{b1_tile_atom, b1_word_popc_dot};

#[test]
fn each_shape_picks_its_own_atom_and_each_operation_its_own_name() {
    for (m, n, k, shape) in [
        (8, 8, 128, "m8n8k128"),
        (16, 8, 128, "m16n8k128"),
        (16, 8, 256, "m16n8k256"),
    ] {
        for (op, suffix) in [(BitOp::And, "and_popc"), (BitOp::Xor, "xor_popc")] {
            let atom = b1_tile_atom(m, n, k, op).unwrap_or_else(|| panic!("{shape} {op:?}"));
            assert_eq!(
                atom.name(),
                format!("nvidia.mma.sync.{shape}.b1.{suffix}.s32"),
                "{shape} {op:?}"
            );
            assert_eq!(atom.bit_op(), Some(op), "{shape} {op:?}");
            assert_eq!(atom.dims(0), (m, k), "{shape}: A");
            assert_eq!(atom.dims(1), (k, n), "{shape}: B");
            assert_eq!(atom.dims(2), (m, n), "{shape}: C");
        }
    }
    for (m, n, k) in [
        (8, 8, 256),
        (8, 8, 64),
        (16, 8, 64),
        (16, 16, 128),
        (8, 16, 128),
    ] {
        assert!(b1_tile_atom(m, n, k, BitOp::And).is_none(), "{m}x{n}x{k}");
    }
}

/// A row count no atom has picks none, whatever `n` and `k` say: each atom is its own exact triple.
#[test]
fn a_row_count_no_atom_has_picks_none() {
    for (m, n, k) in [
        (4, 8, 128),
        (32, 8, 128),
        (24, 8, 256),
        (8, 8, 512),
        (1, 8, 128),
        (16, 8, 192),
    ] {
        for op in [BitOp::And, BitOp::Xor] {
            assert!(b1_tile_atom(m, n, k, op).is_none(), "{m}x{n}x{k} {op:?}");
        }
    }
}

/// The two sides of a word-form dot product are the same length; a pair that is not one is a caller's error, not a count
/// over the shorter side.
#[test]
#[should_panic(expected = "equal lengths")]
fn unequal_sides_are_refused() {
    let _ = b1_word_popc_dot(&[true; 40], &[true; 32], BitOp::And);
}
