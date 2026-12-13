// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a [`crate::ir::ScalarExpr::IntOp3`] computes** (PTX ISA 9.5: `lop3`, `prmt`, `shf`, `cvt.pack`), on the
//! 32-bit patterns of its operands.

use crate::ir::{DpxOp, DpxType, IntOp3, PrmtMode};

/// The result word of `op` over `a`, `b` and `c`.
pub(super) fn apply(op: IntOp3, a: u32, b: u32, c: u32) -> u32 {
    match op {
        IntOp3::Lop3(lut) => lop3(lut, a, b, c),
        IntOp3::Prmt(mode) => prmt(mode, a, b, c),
        IntOp3::FunnelShift { left, clamp } => funnel(left, clamp, a, b, c),
        IntOp3::PackSat { signed, bits } => {
            pack_sat(signed, u32::from(bits), [a as i32, b as i32], c)
        }
        IntOp3::Bfe { signed } => bfe(signed, a, b & 0xff, c & 0xff),
        IntOp3::Bfi => bfi(a, b, c & 0xff, c >> 8 & 0xff),
        IntOp3::MadHi { signed } => mad_hi(signed, a, b, c),
        IntOp3::Dp4a { a_signed, b_signed } => dp4a((a, a_signed), (b, b_signed), c),
        IntOp3::Dpx(op, ty) => dpx(op, ty, [a, b, c]),
    }
}

/// The low `len` bits set.
fn low_bits(len: u32) -> u32 {
    if len >= 32 { u32::MAX } else { (1 << len) - 1 }
}

fn bfe(signed: bool, a: u32, pos: u32, len: u32) -> u32 {
    // the field's bits that lie inside `a`, the first at bit 0
    let inside = if pos < 32 { a >> pos } else { 0 };
    let field = inside & low_bits(len.min(32 - pos.min(32)));
    let negative = signed && len != 0 && a >> (pos + len - 1).min(31) & 1 != 0;
    if negative {
        field | !low_bits(len.min(32 - pos.min(32)))
    } else {
        field
    }
}

fn bfi(a: u32, b: u32, pos: u32, len: u32) -> u32 {
    if pos >= 32 {
        return b;
    }
    let mask = low_bits(len) << pos;
    b & !mask | a << pos & mask
}

fn mad_hi(signed: bool, a: u32, b: u32, c: u32) -> u32 {
    let product = if signed {
        (i64::from(a as i32) * i64::from(b as i32)) as u64
    } else {
        u64::from(a) * u64::from(b)
    };
    ((product >> 32) as u32).wrapping_add(c)
}

fn dp4a((a, a_signed): (u32, bool), (b, b_signed): (u32, bool), c: u32) -> u32 {
    let byte = |x: u32, i: usize, signed: bool| {
        let v = x.to_le_bytes()[i];
        if signed {
            i32::from(v as i8)
        } else {
            i32::from(v)
        }
    };
    (0..4).fold(c, |d, i| {
        d.wrapping_add((byte(a, i, a_signed) * byte(b, i, b_signed)) as u32)
    })
}

fn dpx(op: DpxOp, ty: DpxType, words: [u32; 3]) -> u32 {
    let (halves, signed, relu) = match ty {
        DpxType::U32 => (false, false, false),
        DpxType::S32 => (false, true, false),
        DpxType::S32Relu => (false, true, true),
        DpxType::U16x2 => (true, false, false),
        DpxType::S16x2 => (true, true, false),
        DpxType::S16x2Relu => (true, true, true),
    };
    let width = if halves { 16 } else { 32 };
    let mask = u32::MAX >> (32 - width);
    // a lane as the number it names
    let read = |v: u32| {
        if signed {
            i64::from((v << (32 - width)) as i32 >> (32 - width))
        } else {
            i64::from(v & mask)
        }
    };
    let lane = |at: u32| {
        let [a, b, c] = words.map(|w| w >> at);
        let (x, y, z) = (read(a), read(b), read(c));
        let v = match op {
            DpxOp::Max3 => x.max(y).max(z),
            DpxOp::Min3 => x.min(y).min(z),
            DpxOp::AddMax => read(a.wrapping_add(b)).max(z),
            DpxOp::AddMin => read(a.wrapping_add(b)).min(z),
        };
        let v = if relu { v.max(0) } else { v };
        (v as u32 & mask) << at
    };
    if halves { lane(0) | lane(16) } else { lane(0) }
}

/// The OR of the minterms `lut` names.
fn lop3(lut: u8, a: u32, b: u32, c: u32) -> u32 {
    let term = |i: u32| {
        let pick = |x: u32, bit: u32| if i & bit != 0 { x } else { !x };
        pick(a, 4) & pick(b, 2) & pick(c, 1)
    };
    (0..8)
        .filter(|i| lut >> i & 1 != 0)
        .fold(0, |acc, i| acc | term(i))
}

/// The source byte numbers of bytes 3, 2, 1, 0 of the result, one row per `c & 3`.
const fn selectors(mode: PrmtMode) -> Option<[[u8; 4]; 4]> {
    Some(match mode {
        PrmtMode::Bytes => return None,
        PrmtMode::F4e => [[3, 2, 1, 0], [4, 3, 2, 1], [5, 4, 3, 2], [6, 5, 4, 3]],
        PrmtMode::B4e => [[5, 6, 7, 0], [6, 7, 0, 1], [7, 0, 1, 2], [0, 1, 2, 3]],
        PrmtMode::Rc8 => [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]],
        PrmtMode::Ecl => [[3, 2, 1, 0], [3, 2, 1, 1], [3, 2, 2, 2], [3, 3, 3, 3]],
        PrmtMode::Ecr => [[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 1, 0], [3, 2, 1, 0]],
        PrmtMode::Rc16 => [[1, 0, 1, 0], [3, 2, 3, 2], [1, 0, 1, 0], [3, 2, 3, 2]],
    })
}

fn prmt(mode: PrmtMode, a: u32, b: u32, c: u32) -> u32 {
    let source = u64::from(b) << 32 | u64::from(a);
    let byte = |n: u32| (source >> (8 * n)) as u8;
    let row = selectors(mode).map(|rows| rows[(c & 3) as usize]);
    let out = std::array::from_fn(|i| match row {
        Some(row) => byte(u32::from(row[3 - i])),
        None => {
            // a 4-bit selector per byte: its top bit replicates the source byte's sign
            let ctl = c >> (4 * i);
            let v = byte(ctl & 7);
            if ctl & 8 == 0 {
                v
            } else if v & 0x80 == 0 {
                0
            } else {
                0xFF
            }
        }
    });
    u32::from_le_bytes(out)
}

fn funnel(left: bool, clamp: bool, a: u32, b: u32, c: u32) -> u32 {
    let n = if clamp { c.min(32) } else { c & 31 };
    let value = u64::from(b) << 32 | u64::from(a);
    if left {
        ((value << n) >> 32) as u32
    } else {
        (value >> n) as u32
    }
}

/// `b` then `a`, each saturated to `bits` bits, in the low bits; the low bits of `c` above them.
fn pack_sat(signed: bool, bits: u32, [a, b]: [i32; 2], c: u32) -> u32 {
    let (lo, hi) = if signed {
        (-(1_i32 << (bits - 1)), (1_i32 << (bits - 1)) - 1)
    } else {
        (0, (1_i32 << bits) - 1)
    };
    let mask = (1_u64 << bits) - 1;
    let field = |v: i32| u64::from(v.clamp(lo, hi) as u32) & mask;
    let packed = field(a) << bits | field(b);
    (u64::from(c) << (2 * bits) | packed) as u32
}
