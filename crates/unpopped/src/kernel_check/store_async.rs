// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the element store into another block's memory that completes on that block's `mbarrier`
//! (`Stmt::StoreAsyncCluster`; ROADMAP U92). With a combine, the `redOp` and type pairs are those of PTX ISA 9.5
//! 9.7.15.7, the same set a bulk copy into another block takes.

use super::bulk_peer::cluster_reduction;
use super::mbar::{check_mbar, names_clusters};
use super::{Scope, check_expr, check_place};
use crate::kernel::{BufferRole, KernelError, KernelFn, Place, ReleaseAsyncKind, Stmt};
use crate::types::{Ty, elem_bits};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::MbarrierUnsupported { what }
}

fn release_refusal(what: &'static str) -> KernelError {
    KernelError::TypeMismatch { what }
}

/// A release store: a writable buffer, and one value (8 to 64 bits), two (32 or 64 bits) or four (32 bits).
fn check_release_store(
    elem: unpopped_vocab::ElementKind,
    role: BufferRole,
    n: usize,
) -> Result<(), KernelError> {
    if !matches!(role, BufferRole::Write | BufferRole::ReadWrite) {
        return Err(release_refusal(
            "a ReleaseAsyncGlobal store to a buffer that is not writable",
        ));
    }
    let width_ok = match n {
        1 => matches!(elem_bits(elem), 8 | 16 | 32 | 64),
        2 => matches!(elem_bits(elem), 32 | 64),
        4 => elem_bits(elem) == 32,
        _ => false,
    };
    if width_ok {
        Ok(())
    } else {
        Err(release_refusal(
            "a ReleaseAsyncGlobal store of a value count its element width does not take",
        ))
    }
}

/// A release add: a `ReadWrite` buffer of `U32`, `I32`, `U64` or `I64`, and one value.
fn check_release_add(
    elem: unpopped_vocab::ElementKind,
    role: BufferRole,
    n: usize,
) -> Result<(), KernelError> {
    use unpopped_vocab::ElementKind::{I32, I64, U32, U64};
    if role != BufferRole::ReadWrite || n != 1 {
        return Err(release_refusal(
            "a ReleaseAsyncGlobal add needs a ReadWrite buffer and one value",
        ));
    }
    if matches!(elem, U32 | I32 | U64 | I64) {
        Ok(())
    } else {
        Err(release_refusal(
            "a ReleaseAsyncGlobal add on other than U32, I32, U64 or I64",
        ))
    }
}

/// Check a `Stmt::ReleaseAsyncGlobal`: a buffer element of a writable buffer, values of its element type in a count its
/// width allows, an add only on `U32`, `I32`, `U64`, `I64` of a `ReadWrite` buffer, and a `Device` or `System` scope.
pub(super) fn check_release_async_global(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::ReleaseAsyncGlobal {
        kind,
        place,
        value,
        scope,
    } = st
    else {
        unreachable!("called for a ReleaseAsyncGlobal");
    };
    let bad = |what| Err(KernelError::TypeMismatch { what });
    if !matches!(place, Place::Logical { .. }) {
        return bad("a ReleaseAsyncGlobal on other than a buffer element");
    }
    if !matches!(
        scope,
        crate::exec::Scope::Device | crate::exec::Scope::System
    ) {
        return bad("a ReleaseAsyncGlobal at a scope other than Device or System");
    }
    let (elem, role) = check_place(k, place, sc)?;
    match kind {
        ReleaseAsyncKind::Store => check_release_store(elem, role, value.len())?,
        ReleaseAsyncKind::Add => check_release_add(elem, role, value.len())?,
    }
    for v in value {
        if check_expr(k, v, sc)? != Ty::Scalar(elem) {
            return bad("a ReleaseAsyncGlobal value other than the buffer's element type");
        }
    }
    Ok(())
}

/// Check a `Stmt::StoreAsyncCluster`: a launch that names clusters, a `ClusterPeer` destination, a value of its element
/// type, a 32 or 64-bit element, a listed reduction if any, and a `Shared` 64-bit barrier.
pub(super) fn check_store_async_cluster(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::StoreAsyncCluster {
        dst,
        value,
        op,
        bar,
    } = st
    else {
        unreachable!("check_store_async_cluster is called for a StoreAsyncCluster");
    };
    if !names_clusters(k)? {
        return Err(refuse(
            "a store into another block in a launch that does not name clusters",
        ));
    }
    if !matches!(dst, Place::ClusterPeer { .. }) {
        return Err(refuse("a destination that is not a ClusterPeer place"));
    }
    let (elem, _) = check_place(k, dst, sc)?;
    // one element, or a packed value of the destination's element type: `.v2` and `.v4`, or the whole 128 bits (`.b128`)
    let lanes = match check_expr(k, value, sc)? {
        Ty::Scalar(e) if e == elem => 1,
        Ty::Packed(e, n) if e == elem => n,
        _ => {
            return Err(KernelError::TypeMismatch {
                what: "a StoreAsyncCluster value and destination element type",
            });
        }
    };
    check_cluster_value_form(elem, lanes, op.is_some())?;
    if op.is_some_and(|op| !cluster_reduction(op, elem)) {
        return Err(refuse(
            "a reduction that is not listed for this element type in another block",
        ));
    }
    check_mbar(
        k,
        &Stmt::MbarArrive {
            bar: bar.clone(),
            tx: None,
        },
        sc,
    )
}

/// The element width of a one-element value, or the packed form of a `lanes`-element one. `reduces` says the store
/// combines into the destination.
fn check_cluster_value_form(
    elem: ElementKind,
    lanes: u8,
    reduces: bool,
) -> Result<(), KernelError> {
    if lanes == 1 {
        if !matches!(elem_bits(elem), 32 | 64) {
            return Err(refuse("an element that is not 32 or 64 bits"));
        }
    } else {
        // PTX ISA 9.5 9.7.10.12: `.v2` takes 32- and 64-bit types, `.v4` takes 32-bit types, and `.b128` is 128 bits of any
        // type. The combine forms (`red.async`) have no vector form.
        let bits = elem_bits(elem);
        let form_ok = match lanes {
            2 => matches!(bits, 32 | 64) || bits * 2 == 128,
            4 => bits == 32 || bits * 4 == 128,
            n => bits * usize::from(n) == 128,
        };
        if !form_ok {
            return Err(refuse(
                "a packed value that is not a .v2, a .v4 or a 128-bit store of this element type",
            ));
        }
        if reduces {
            return Err(refuse(
                "a reduction of a packed value (red.async has no vector form)",
            ));
        }
    }
    Ok(())
}
