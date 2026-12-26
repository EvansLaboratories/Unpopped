// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::MatrixLoad` and `Stmt::MatrixStore` (ROADMAP U8b, `docs/options-u8-copy-atoms.md` S2). A matrix load is a rendezvous of
//! one 32-lane warp, so the launch's subgroup size is exactly 32; `count` is 1, 2 or 4; the source is a place of a
//! `Shared` allocation of 16-bit or 8-bit elements; the fragment is a `Private`, statically sized allocation of the
//! source's element type: `2 * count` elements for 16 bits, `8 * count` for an 8-bit load, `4 * count` for an 8-bit store.
//! The 8-bit forms are `trans` only, and an 8-bit load takes 1 or 2 tiles (PTX ISA 9.5, `ldmatrix`/`stmatrix`).
//! A load from an `I4` place is `.s8.s4` (`m8n16`): no `trans`, an `I8` fragment of `4 * count` elements.

use super::{Scope, check_place};
use crate::exec::{Extent, MemorySpace};
use crate::kernel::{KernelError, KernelFn, Place, Stmt};
use crate::types::elem_bits;
use unpopped_vocab::ElementKind;

fn refuse_load(what: &'static str) -> KernelError {
    KernelError::MatrixLoadUnsupported { what }
}

fn refuse_store(what: &'static str) -> KernelError {
    KernelError::MatrixStoreUnsupported { what }
}

/// Check a `Stmt::MatrixLoad`.
pub(super) fn check_matrix_load(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::MatrixLoad {
        count,
        src,
        dst,
        trans,
    } = st
    else {
        unreachable!("check_matrix_load is called for a MatrixLoad");
    };
    check_matrix(k, (*count, *trans, false), (src, *dst), sc, refuse_load)
}

/// Check a `Stmt::MatrixStore`: the same shape as a load with the roles of the two operands exchanged.
pub(super) fn check_matrix_store(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::MatrixStore {
        count,
        dst,
        src,
        trans,
    } = st
    else {
        unreachable!("check_matrix_store is called for a MatrixStore");
    };
    check_matrix(k, (*count, *trans, true), (dst, *src), sc, refuse_store)
}

/// The elements of one matrix tile each lane holds, by element width: 2 for 16 bits, 8 or 4 for 8 bits (a load or a store), 4 for
/// a widening `.s8.s4` load (`m8n16`, load only, without `trans`).
fn elements_per_lane(
    (elem, widening): (ElementKind, bool),
    (trans, store): (bool, bool),
    refuse: fn(&'static str) -> KernelError,
) -> Result<u32, KernelError> {
    Ok(match (elem_bits(elem), store) {
        (4, false) if widening => {
            if trans {
                return Err(refuse("a 4-bit matrix with trans"));
            }
            4
        }
        (16, _) => 2,
        (8, false) => 8,
        (8, true) => 4,
        _ => {
            return Err(refuse(
                "a matrix place whose elements are not 16 or 8 bits (or a 4-bit signed load)",
            ));
        }
    })
}

/// The register fragment `frag` of a matrix load or store: a `Private` allocation of `len` elements of the place's type, or
/// `I8` when a 4-bit load widens.
fn check_fragment(
    k: &KernelFn,
    frag: u32,
    (elem, widening): (ElementKind, bool),
    len: u32,
    refuse: fn(&'static str) -> KernelError,
) -> Result<(), KernelError> {
    let Some(d) = k.allocs.get(frag as usize) else {
        return Err(refuse("a fragment that is not a declared allocation"));
    };
    if d.space != MemorySpace::Private {
        return Err(refuse("a fragment outside Private memory"));
    }
    let fragment = if widening { ElementKind::I8 } else { elem };
    if d.elem != fragment {
        return Err(refuse("a fragment whose element type is not the place's"));
    }
    if d.extent != Extent::Static(len) {
        return Err(refuse(
            "a fragment whose length is not the shape's elements per lane times count",
        ));
    }
    Ok(())
}

/// What a matrix load or store needs: a 32-lane launch, a tile count, a `Shared` 16-bit or 8-bit place and a `Private`
/// fragment.
fn check_matrix(
    k: &KernelFn,
    (count, trans, store): (u32, bool, bool),
    (place, frag): (&Place, u32),
    sc: &Scope,
    refuse: fn(&'static str) -> KernelError,
) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if !matches!(launch.subgroup, Some(s) if s.min == 32 && s.max == 32) {
        return Err(refuse("a launch whose subgroup size is not exactly 32"));
    }
    if !matches!(count, 1 | 2 | 4) {
        return Err(refuse("a tile count other than 1, 2 or 4"));
    }
    let Place::Alloc { alloc, .. } = place else {
        return Err(refuse(
            "a matrix place that is not a Shared allocation place",
        ));
    };
    if k.allocs
        .get(*alloc as usize)
        .is_none_or(|a| a.space != MemorySpace::Shared)
    {
        return Err(refuse(
            "a matrix place that is not a Shared allocation place",
        ));
    }
    let (elem, _) = check_place(k, place, sc)?;
    let widening = elem == ElementKind::I4 && !store;
    let per_lane = elements_per_lane((elem, widening), (trans, store), refuse)?;
    if elem_bits(elem) == 8 {
        if !trans {
            return Err(refuse("an 8-bit matrix without trans"));
        }
        if !store && count == 4 {
            return Err(refuse("an 8-bit matrix load of 4 tiles"));
        }
    }
    check_fragment(k, frag, (elem, widening), per_lane * count, refuse)
}
