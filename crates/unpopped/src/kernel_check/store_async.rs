// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the element store into another block's memory that completes on that block's `mbarrier`
//! (`Stmt::StoreAsyncCluster`; ROADMAP U92). With a combine, the `redOp` and type pairs are those of PTX ISA 9.5
//! 9.7.15.7, the same set a bulk copy into another block takes.

use super::bulk_peer::cluster_reduction;
use super::mbar::{check_mbar, names_clusters};
use super::{Scope, check_expr, check_place};
use crate::kernel::{KernelError, KernelFn, Place, Stmt};
use crate::types::{Ty, elem_bits};

fn refuse(what: &'static str) -> KernelError {
    KernelError::MbarrierUnsupported { what }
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
