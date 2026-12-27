// SPDX-License-Identifier: MIT OR Apache-2.0
//! The 1-bit NVIDIA `mma.sync.aligned` atoms `m8n8k128`, `m16n8k128` and `m16n8k256` as data (ROADMAP U7 theme 3): the
//! operands are `B1`, the accumulator `I32`, and the atom's [`BitOp`] says whether the bits are combined with `and` or
//! `xor` before they are counted (PTX `.and.popc`, `.xor.popc`). Additive: constructors only, no new statement and no
//! new element kind; the one new datum is the `bit_op` flag on [`MmaAtom`].
//!
//! **Source.** PTX ISA 9.5 (text of the public PDF, outside every repo), single source: section 9.7.16.5.5 `m8n8k128`
//! (A Figure 65 p. 546, B Figure 66 p. 547, C Figure 67 p. 548); 9.7.16.5.12 `m16n8k128` (A Figure 100 p. 583, B Figure
//! 101 p. 585, C Figure 102 p. 585); 9.7.16.5.13 `m16n8k256` (A Figure 103 p. 586, B Figures 104 and 105 pp. 588-589, C
//! Figure 106). Formulas read from the page text; the figures are cited by number.
//!
//! **How a 1-bit `TileMma` is lowered (ROADMAP U75).** Two shapes only: (1) the PTX `.b1` `.and.popc`/`.xor.popc` atom
//! above, picked by [`b1_tile_atom`] when the tile shape is one the atom covers; (2) the scalar-word count,
//! [`b1_word_popc_dot`]: pack each row of `A` and each column of `B` into `u32` words and sum one scalar `popc` of
//! `a_word op b_word` per word pair (CUDA `__popc`, `popc.b32`), which the oracle now runs. Neither compares a count
//! against a threshold. A per-field count in a packed register is `UnaryOp::Popc` of a packed value (built, run by the
//! oracle, `tests/kernel_popc_lanes.rs`). The count-then-compare statement and a vector `Clz` are held; no lowering
//! spells them.

use unpopped_vocab::ElementKind::{B1, I32};

use crate::exec::Scope;
use crate::mma::{AtomSpec, BitOp, MmaAtom, c_m16n8, flat};
use unpopped_vocab::layout_algebra::Layout;

fn build(name: &str, mnk: (u32, u32, u32), layouts: [&Layout; 3], op: BitOp) -> MmaAtom {
    MmaAtom::new(
        AtomSpec {
            name,
            mnk,
            dtypes: (B1, B1, I32),
            scope: Scope::Subgroup,
            lanes: 32,
        },
        layouts,
    )
    .and_then(|a| a.with_bit_op(op))
    .expect("the PTX 1-bit fragment layouts are bijections")
}

fn suffix(op: BitOp) -> &'static str {
    match op {
        BitOp::And => "and_popc",
        BitOp::Xor => "xor_popc",
    }
}

impl MmaAtom {
    /// `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32` with `.and.popc` or `.xor.popc` (PTX ISA 9.5 s9.7.16.5.5).
    #[must_use]
    pub fn nvidia_m8n8k128_b1_s32(op: BitOp) -> Self {
        // A: row = lane / 4, col = (lane % 4) * 32 + i; B: row = (lane % 4) * 32 + i, col = lane / 4; C: row = lane / 4,
        // col = (lane % 4) * 2 + i
        let name = format!("nvidia.mma.sync.m8n8k128.b1.{}.s32", suffix(op));
        build(
            &name,
            (8, 8, 128),
            [
                &flat(&[(4, 256), (8, 1), (32, 8)]),
                &flat(&[(4, 32), (8, 128), (32, 1)]),
                &flat(&[(4, 16), (8, 1), (2, 8)]),
            ],
            op,
        )
    }

    /// `mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32` with `.and.popc` or `.xor.popc` (PTX ISA 9.5 s9.7.16.5.12).
    #[must_use]
    pub fn nvidia_m16n8k128_b1_s32(op: BitOp) -> Self {
        // A: row = lane / 4 (+8 for i >= 32), col = (lane % 4) * 32 + i % 32; B as m8n8k128 with K = 128
        let name = format!("nvidia.mma.sync.m16n8k128.b1.{}.s32", suffix(op));
        build(
            &name,
            (16, 8, 128),
            [
                &flat(&[(4, 512), (8, 1), (32, 16), (2, 8)]),
                &flat(&[(4, 32), (8, 128), (32, 1)]),
                &c_m16n8(),
            ],
            op,
        )
    }

    /// `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32` with `.and.popc` or `.xor.popc` (PTX ISA 9.5 s9.7.16.5.13).
    #[must_use]
    pub fn nvidia_m16n8k256_b1_s32(op: BitOp) -> Self {
        // A: row = lane / 4 (+8 where bit 5 of i is set), col = (lane % 4) * 32 + i % 32 (+128 for i >= 64); B: row =
        // (lane % 4) * 32 + i % 32 (+128 for i >= 32), col = lane / 4
        let name = format!("nvidia.mma.sync.m16n8k256.b1.{}.s32", suffix(op));
        build(
            &name,
            (16, 8, 256),
            [
                &flat(&[(4, 512), (8, 1), (32, 16), (2, 8), (2, 2048)]),
                &flat(&[(4, 32), (8, 256), (32, 1), (2, 128)]),
                &c_m16n8(),
            ],
            op,
        )
    }
}

/// The 1-bit atom a `TileMma` over `B1` tiles of `m` by `k` times `k` by `n` lowers to, or `None` when no atom has that
/// exact shape (the emitter then uses [`b1_word_popc_dot`]'s scalar-word form, or declines by name).
#[must_use]
pub fn b1_tile_atom(m: u32, n: u32, k: u32, op: BitOp) -> Option<MmaAtom> {
    match (m, n, k) {
        (8, 8, 128) => Some(MmaAtom::nvidia_m8n8k128_b1_s32(op)),
        (16, 8, 128) => Some(MmaAtom::nvidia_m16n8k128_b1_s32(op)),
        (16, 8, 256) => Some(MmaAtom::nvidia_m16n8k256_b1_s32(op)),
        _ => None,
    }
}

/// The scalar-word form of one `B1` dot product: `sum over words of popc(a_word op b_word)`, the bits of each side packed
/// least-significant first into `u32` words (bit `l` of word `l / 32` is element `l`). The two sides are the same length;
/// a short last word is zero padded, which adds nothing under `and` or `xor`.
#[must_use]
pub fn b1_word_popc_dot(a: &[bool], b: &[bool], op: BitOp) -> u32 {
    assert_eq!(a.len(), b.len(), "a dot product pairs equal lengths");
    let pack = |bits: &[bool]| -> Vec<u32> {
        bits.chunks(32)
            .map(|w| {
                w.iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &x)| acc | (u32::from(x) << i))
            })
            .collect()
    };
    pack(a)
        .into_iter()
        .zip(pack(b))
        .map(|(x, y)| {
            match op {
                BitOp::And => x & y,
                BitOp::Xor => x ^ y,
            }
            .count_ones()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_word_form_matches_the_bit_serial_sum_and_the_atom_is_picked_by_shape() {
        for (len, seed) in [(1usize, 3u32), (32, 5), (33, 7), (128, 11), (256, 13)] {
            let bit = |s: u32, i: usize| {
                (s.wrapping_mul(2_654_435_761)
                    .wrapping_add(i as u32 * 40_503)
                    >> 9)
                    & 1
                    == 1
            };
            let a: Vec<bool> = (0..len).map(|i| bit(seed, i)).collect();
            let b: Vec<bool> = (0..len).map(|i| bit(seed + 1, i)).collect();
            let serial = |f: fn(bool, bool) -> bool| {
                a.iter().zip(&b).filter(|(x, y)| f(**x, **y)).count() as u32
            };
            assert_eq!(b1_word_popc_dot(&a, &b, BitOp::And), serial(|x, y| x & y));
            assert_eq!(b1_word_popc_dot(&a, &b, BitOp::Xor), serial(|x, y| x ^ y));
        }
        assert!(
            b1_tile_atom(8, 8, 128, BitOp::And).is_some_and(|a| a.bit_op() == Some(BitOp::And))
        );
        assert!(b1_tile_atom(16, 8, 256, BitOp::Xor).is_some());
        assert!(b1_tile_atom(8, 8, 256, BitOp::Xor).is_none());
    }
}
