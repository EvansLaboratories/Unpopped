// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the element store into another block's memory that completes on that block's `mbarrier`
//! (`Stmt::StoreAsyncCluster`; ROADMAP U92). With a combine, the `redOp` and type pairs are those of PTX ISA 9.5
//! 9.7.15.7, the same set a bulk copy into another block takes.

use super::bulk_peer::cluster_reduction;
use super::mbar::{check_mbar, names_clusters};
use super::{Scope, check_expr, check_place};
use crate::kernel::{BufferRole, KernelError, KernelFn, Place, ReleaseAsyncKind, Stmt};
use crate::types::{Ty, elem_bits};

fn refuse(what: &'static str) -> KernelError {
    KernelError::MbarrierUnsupported { what }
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
    let bits = elem_bits(elem);
    match kind {
        ReleaseAsyncKind::Store => {
            if !matches!(role, BufferRole::Write | BufferRole::ReadWrite) {
                return bad("a ReleaseAsyncGlobal store to a buffer that is not writable");
            }
            let width_ok = match value.len() {
                1 => matches!(bits, 8 | 16 | 32 | 64),
                2 => matches!(bits, 32 | 64),
                4 => bits == 32,
                _ => false,
            };
            if !width_ok {
                return bad(
                    "a ReleaseAsyncGlobal store of a value count its element width does not take",
                );
            }
        }
        ReleaseAsyncKind::Add => {
            if role != BufferRole::ReadWrite || value.len() != 1 {
                return bad("a ReleaseAsyncGlobal add needs a ReadWrite buffer and one value");
            }
            if !matches!(
                elem,
                unpopped_vocab::ElementKind::U32
                    | unpopped_vocab::ElementKind::I32
                    | unpopped_vocab::ElementKind::U64
                    | unpopped_vocab::ElementKind::I64
            ) {
                return bad("a ReleaseAsyncGlobal add on other than U32, I32, U64 or I64");
            }
        }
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
    if check_expr(k, value, sc)? != Ty::Scalar(elem) {
        return Err(KernelError::TypeMismatch {
            what: "a StoreAsyncCluster value and destination element type",
        });
    }
    if !matches!(elem_bits(elem), 32 | 64) {
        return Err(refuse("an element that is not 32 or 64 bits"));
    }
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
