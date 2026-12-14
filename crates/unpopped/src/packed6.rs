// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The packed 6-bit buffer layout** (union row CUDA 61; PTX ISA 9.5 figure "Layout for .b6x16_p32"): elements lie end to
//! end, least significant bit first, so element `i` is bits `6 i .. 6 i + 6` of the byte stream and four elements fill
//! three bytes.
//!
//! An element still lives in an 8-bit container everywhere it is computed with (`docs/design-f6-storage.md`). A kernel reads
//! the stream as bytes and takes a code out of a group with [`element`]; it writes whole groups with [`group`] and [`byte`],
//! so no two writers share a byte. The host converts a whole buffer with [`pack`] and [`unpack`], and the unpacked bytes are
//! an `F6` buffer as they stand. A kernel gets codes, not `F6` values: no `Bitcast` to an `F6` type is defined.

use unpopped_vocab::ElementKind::{U8, U32};

use crate::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};

/// Elements in a group.
pub const ELEMENTS: u32 = 4;
/// Bytes in a group.
pub const BYTES: u32 = 3;
const MASK: u8 = 0x3F;

/// Bytes a stream of `n` elements takes, a partial trailing byte counted whole.
#[must_use]
pub const fn packed_len(n: usize) -> usize {
    (n / 4) * 3 + ((n % 4) * 6).div_ceil(8)
}

/// Pack one 6-bit code per input byte (the two high bits ignored) into the stream; unused trailing bits are zero.
#[must_use]
pub fn pack(codes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; packed_len(codes.len())];
    for (i, &code) in codes.iter().enumerate() {
        let (at, shift) = (i * 6 / 8, i * 6 % 8);
        let wide = u16::from(code & MASK) << shift;
        let [low, high] = wide.to_le_bytes();
        out[at] |= low;
        if shift > 2 {
            out[at + 1] |= high;
        }
    }
    out
}

/// The first `n` codes of a stream, one per byte; `None` when the stream is shorter than `n` elements.
#[must_use]
pub fn unpack(stream: &[u8], n: usize) -> Option<Vec<u8>> {
    if stream.len() < packed_len(n) {
        return None;
    }
    Some(
        (0..n)
            .map(|i| {
                let (at, shift) = (i * 6 / 8, i * 6 % 8);
                let high = if shift > 2 { stream[at + 1] } else { 0 };
                let wide = u16::from_le_bytes([stream[at], high]);
                (wide >> shift).to_le_bytes()[0] & MASK
            })
            .collect(),
    )
}

fn int(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn op(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn cast(v: ScalarExpr, to: unpopped_vocab::ElementKind) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(v),
        CastSpec {
            to,
            round: RoundMode::TowardZero,
            sat: Saturation::Wrap,
        },
    )
}

/// The `U32` word of one group from its three `U8` bytes, in stream order; and, the other way, from [`word`].
#[must_use]
pub fn group(bytes: [ScalarExpr; 3]) -> ScalarExpr {
    let [a, b, c] = bytes.map(|v| cast(v, U32));
    let b = op(BinaryOp::Shl, b, int(8));
    let c = op(BinaryOp::Shl, c, int(16));
    op(BinaryOp::BitOr, a, op(BinaryOp::BitOr, b, c))
}

/// The code (`U32`, `0..64`) of element `k` of a group word; `k` is a `U32` in `0..4`.
#[must_use]
pub fn element(word: ScalarExpr, k: ScalarExpr) -> ScalarExpr {
    let shift = ScalarExpr::Mul(Box::new(k), Box::new(int(6)));
    op(
        BinaryOp::BitAnd,
        op(BinaryOp::Shr, word, shift),
        int(MASK.into()),
    )
}

/// The group word of four codes (`U32`, the high bits of each ignored).
#[must_use]
pub fn word(codes: [ScalarExpr; 4]) -> ScalarExpr {
    let [a, b, c, d] = codes.map(|v| op(BinaryOp::BitAnd, v, int(MASK.into())));
    let b = op(BinaryOp::Shl, b, int(6));
    let c = op(BinaryOp::Shl, c, int(12));
    let d = op(BinaryOp::Shl, d, int(18));
    op(
        BinaryOp::BitOr,
        op(BinaryOp::BitOr, a, b),
        op(BinaryOp::BitOr, c, d),
    )
}

/// Byte `j` (`0..3`) of a group word, as `U8`.
#[must_use]
pub fn byte(word: ScalarExpr, j: u32) -> ScalarExpr {
    let shifted = op(BinaryOp::Shr, word, int(8 * j));
    cast(op(BinaryOp::BitAnd, shifted, int(0xFF)), U8)
}
