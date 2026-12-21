// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the bulk copies that combine at the destination or land in another block's memory
//! (`Stmt::CopyBulkReduce`, `Stmt::CopyBulkCluster`; ROADMAP U94). The `redOp` and type pairs are the table of PTX ISA
//! 9.5 9.7.10.28.4.2, which differs between a global and a `shared::cluster` destination.

use super::mbar::{check_copy_bulk_store, check_mbar, names_clusters, refuse_bulk};
use super::{Scope, check_place};
use crate::exec::MemorySpace;
use crate::kernel::{AtomicOp, KernelError, KernelFn, Place, Stmt};
use crate::types::elem_bits;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64, I32, I64, U32, U64};

/// Whether `op` on elements of type `t` is a listed reduction into global memory.
fn global_reduction(op: AtomicOp, t: ElementKind) -> bool {
    match op {
        AtomicOp::Add => matches!(t, U32 | I32 | U64 | F16 | Bf16 | F32 | F64),
        AtomicOp::Min | AtomicOp::Max => matches!(t, U32 | I32 | U64 | I64 | F16 | Bf16),
        AtomicOp::Inc | AtomicOp::Dec => t == U32,
        AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => matches!(t, U32 | I32 | U64 | I64),
        AtomicOp::Exchange | AtomicOp::AddFtz => false,
    }
}

/// Whether `op` on elements of type `t` is a listed reduction into another block's `Shared` memory.
pub(super) fn cluster_reduction(op: AtomicOp, t: ElementKind) -> bool {
    match op {
        AtomicOp::Add => matches!(t, U32 | I32 | U64),
        AtomicOp::Min | AtomicOp::Max => matches!(t, U32 | I32),
        AtomicOp::Inc | AtomicOp::Dec => t == U32,
        AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => matches!(t, U32 | I32),
        AtomicOp::Exchange | AtomicOp::AddFtz => false,
    }
}

/// Check a `Stmt::CopyBulkReduce`: the operands of a `CopyBulkStore`, a destination that is also readable, and a
/// listed reduction.
pub(super) fn check_copy_bulk_reduce(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::CopyBulkReduce {
        dst,
        src,
        elems,
        op,
    } = st
    else {
        unreachable!("check_copy_bulk_reduce is called for a CopyBulkReduce");
    };
    check_copy_bulk_store(
        k,
        &Stmt::CopyBulkStore {
            dst: dst.clone(),
            src: src.clone(),
            elems: *elems,
            byte_mask: None,
        },
        sc,
    )?;
    let (elem, role) = check_place(k, dst, sc)?;
    if let Place::Logical { buffer, .. } | Place::Peer { buffer, .. } = dst {
        if !role.reads() {
            return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
        }
    }
    if !global_reduction(*op, elem) {
        return Err(refuse_bulk(
            "a reduction that is not listed for this element type in global memory",
        ));
    }
    Ok(())
}

/// The two sides of a `CopyBulkCluster`, returning their element type.
fn check_cluster_operands(
    k: &KernelFn,
    (dst, src): (&Place, &Place),
    elems: u32,
    sc: &Scope,
) -> Result<ElementKind, KernelError> {
    if !matches!(dst, Place::ClusterPeer { .. }) {
        return Err(refuse_bulk("a destination that is not a ClusterPeer place"));
    }
    let shared = matches!(src, Place::Alloc { alloc, .. }
        if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared));
    if !shared {
        return Err(refuse_bulk(
            "a source that is not a Shared allocation place",
        ));
    }
    let (se, _) = check_place(k, src, sc)?;
    let (de, _) = check_place(k, dst, sc)?;
    if de != se {
        return Err(KernelError::TypeMismatch {
            what: "a CopyBulkCluster destination and source element type",
        });
    }
    if elems == 0 || (elem_bits(de) * elems as usize) % 128 != 0 {
        return Err(refuse_bulk("a size that is not a multiple of 16 bytes"));
    }
    Ok(de)
}

/// Check a `Stmt::CopyBulkCluster`: a launch that names clusters, a `ClusterPeer` destination, a `Shared` source of the
/// same element type, a size that is a multiple of 16 bytes, a `Shared` 64-bit barrier, and a listed reduction if any.
pub(super) fn check_copy_bulk_cluster(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::CopyBulkCluster {
        dst,
        src,
        elems,
        op,
        bar,
    } = st
    else {
        unreachable!("check_copy_bulk_cluster is called for a CopyBulkCluster");
    };
    if !names_clusters(k)? {
        return Err(refuse_bulk(
            "a copy into another block in a launch that does not name clusters",
        ));
    }
    let de = check_cluster_operands(k, (dst, src), *elems, sc)?;
    if op.is_some_and(|op| !cluster_reduction(op, de)) {
        return Err(refuse_bulk(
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
