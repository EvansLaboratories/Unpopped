// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::CopyAsync`, `AsyncCommit` and `AsyncWait` (ROADMAP U8 S1,
//! `docs/options-u8-copy-atoms.md`): the destination is a `Shared` allocation place, the source a readable global
//! buffer place (a `Place::Raw` too: ROADMAP U9c, `elems` values of the place's type read from consecutive bytes) of the same element type, and the copy is 4, 8 or 16 bytes. Whether a wait covers a copy, and whether
//! the destination is read too early, depend on run-time control flow, so the oracle traps on those
//! (`AsyncRace`, `AsyncUnwaited`); the checker does not guess.

use super::{Scope, check_expr, check_place, check_place_raw_ok};
use crate::exec::MemorySpace;
use crate::ir::ScalarExpr;
use crate::kernel::{CacheHint, KernelError, KernelFn, Place, Stmt};
use crate::types::{self, Ty, elem_bits};

/// Is `e`, by its form, a multiple of `n`? A constant, a product with a multiple of `n`, or a sum of two multiples.
fn multiple_of(e: &ScalarExpr, n: u32) -> bool {
    match e {
        ScalarExpr::ConstInt(v, _) => v.rem_euclid(i128::from(n)) == 0,
        ScalarExpr::Mul(a, b) => multiple_of(a, n) || multiple_of(b, n),
        ScalarExpr::Add(a, b) => multiple_of(a, n) && multiple_of(b, n),
        ScalarExpr::Cast(inner, _) => multiple_of(inner, n),
        _ => false,
    }
}

/// A copy into a `Shared` allocation of a sub-byte element (ROADMAP U9e) writes whole bytes only if it starts on a byte boundary:
/// its first element's index must be, by its form, a multiple of the elements in a byte, or two copies could share a byte.
pub(super) fn check_subbyte_dst_aligned(
    dst: &Place,
    elem: unpopped_vocab::ElementKind,
    what: &'static str,
) -> Result<(), KernelError> {
    let bits = elem_bits(elem);
    if bits >= 8 {
        return Ok(());
    }
    let Place::Alloc { index, .. } = dst else {
        return Ok(());
    };
    // the fewest elements whose bits fill whole bytes: 8 / gcd(bits, 8)
    let gcd = [4, 2].into_iter().find(|g| bits % g == 0).unwrap_or(1);
    let per_byte = (8 / gcd) as u32;
    if multiple_of(index, per_byte) {
        Ok(())
    } else {
        Err(refuse(what))
    }
}

/// The source twin of [`check_subbyte_dst_aligned`]: a copy of sub-byte elements out of a global buffer reads whole bytes only if
/// its first element starts a byte, so every coordinate of a `Logical` source must be, by its form, a multiple of the elements in a
/// byte (the flat index is then a multiple whatever the strides are).
pub(super) fn check_subbyte_src_aligned(
    src: &Place,
    elem: unpopped_vocab::ElementKind,
    what: &'static str,
) -> Result<(), KernelError> {
    let bits = elem_bits(elem);
    if bits >= 8 {
        return Ok(());
    }
    let Place::Logical { coords, .. } = src else {
        return Ok(());
    };
    let gcd = [4, 2].into_iter().find(|g| bits % g == 0).unwrap_or(1);
    let per_byte = (8 / gcd) as u32;
    if coords.iter().all(|c| multiple_of(c, per_byte)) {
        Ok(())
    } else {
        Err(refuse(what))
    }
}

fn refuse(what: &'static str) -> KernelError {
    KernelError::AsyncUnsupported { what }
}

/// Check an async-copy statement.
/// A `CopyAsync` destination is a place in a `Shared` allocation.
fn check_shared_dst(k: &KernelFn, dst: &Place) -> Result<(), KernelError> {
    let shared = matches!(dst, Place::Alloc { alloc, .. }
        if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared));
    if shared {
        Ok(())
    } else {
        Err(refuse(
            "a CopyAsync destination that is not a Shared allocation place",
        ))
    }
}

/// The size and hints of a `CopyAsync` of `bits` bits: 4, 8 or 16 bytes (16 for `.cg`), and an L2 prefetch of 64, 128 or 256.
fn check_async_size(
    bits: usize,
    cache: CacheHint,
    l2_prefetch: Option<u32>,
) -> Result<(), KernelError> {
    if bits % 8 != 0 || !matches!(bits / 8, 4 | 8 | 16) {
        return Err(refuse("a CopyAsync of other than 4, 8 or 16 bytes"));
    }
    if cache == CacheHint::Global && bits / 8 != 16 {
        return Err(refuse("a CopyAsync .cg of other than 16 bytes"));
    }
    if l2_prefetch.is_some_and(|b| !matches!(b, 64 | 128 | 256)) {
        return Err(refuse(
            "a CopyAsync L2 prefetch size other than 64, 128 or 256",
        ));
    }
    Ok(())
}

pub(super) fn check_async(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::CopyAsync {
        dst,
        src,
        elems,
        valid,
        cache,
        l2_prefetch,
    } = st
    else {
        return Ok(());
    };
    check_shared_dst(k, dst)?;
    let (Place::Logical { buffer, .. } | Place::Raw { buffer, .. }) = src else {
        return Err(refuse(
            "a CopyAsync source that is not a global buffer place",
        ));
    };
    let (de, _) = check_place(k, dst, sc)?;
    let (se, role) = check_place_raw_ok(k, src, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    if de != se {
        return Err(KernelError::TypeMismatch {
            what: "a CopyAsync destination and source element type",
        });
    }
    check_subbyte_dst_aligned(
        dst,
        de,
        "a CopyAsync into a sub-byte Shared allocation at an index that is not a whole byte",
    )?;
    check_subbyte_src_aligned(
        src,
        se,
        "a CopyAsync from a sub-byte global buffer at an index that is not a whole byte",
    )?;
    check_async_size(elem_bits(de) * *elems as usize, *cache, *l2_prefetch)?;
    if let Some(v) = valid {
        let int = matches!(check_expr(k, v, sc)?, Ty::Scalar(t) if types::int_range(t).is_some());
        if !int {
            return Err(refuse("a CopyAsync valid count that is not an integer"));
        }
    }
    Ok(())
}
