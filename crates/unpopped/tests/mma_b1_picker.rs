// SPDX-License-Identifier: MIT OR Apache-2.0
//! The 1-bit tile atom is picked by the exact shape and operation, and each atom says which instruction it is: its PTX-style name,
//! its operand shapes and its bit operation. A shape no atom has picks none.

use unpopped::mma::BitOp;
use unpopped::mma_b1::b1_tile_atom;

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
