// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the `mbarrier` statements (`Stmt::MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`; ROADMAP U8c,
//! `docs/options-u8-copy-atoms.md` S3): the barrier is a place of a `Shared` allocation of 64-bit elements, and every
//! operand (arrival count, transaction bytes, parity) is an integer expression. Whether an arrival is legal (the barrier
//! initialised, no more arrivals than pending) depends on run-time control flow, so the oracle traps on those.

use super::{Scope, check_expr, check_place};
use crate::exec::MemorySpace;
use crate::ir::ScalarExpr;
use crate::kernel::{KernelError, KernelFn, MbarClusterOp, MbarClusterTarget, Place, Stmt};
use crate::types::{self, Ty, elem_bits};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::MbarrierUnsupported { what }
}

pub(super) fn refuse_bulk(what: &'static str) -> KernelError {
    KernelError::BulkCopyUnsupported { what }
}

/// Check a `Stmt::CopyBulk`: a `Shared` destination, a readable global source of the same element type, a size that is a
/// multiple of 16 bytes, and a `Shared` 64-bit barrier.
pub(super) fn check_copy_bulk(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::CopyBulk {
        dst,
        src,
        elems,
        bar,
    } = st
    else {
        unreachable!("check_copy_bulk is called for a CopyBulk");
    };
    let shared = |p: &Place| {
        matches!(p, Place::Alloc { alloc, .. }
            if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared))
    };
    if !shared(dst) {
        return Err(refuse_bulk(
            "a destination that is not a Shared allocation place",
        ));
    }
    if !shared(bar) {
        return Err(refuse_bulk(
            "a barrier that is not a Shared allocation place",
        ));
    }
    let Place::Logical { buffer, .. } = src else {
        return Err(refuse_bulk("a source that is not a global buffer place"));
    };
    let (de, _) = check_place(k, dst, sc)?;
    let (se, role) = check_place(k, src, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    if de != se {
        return Err(KernelError::TypeMismatch {
            what: "a CopyBulk destination and source element type",
        });
    }
    if (elem_bits(de) * *elems as usize) % 128 != 0 || *elems == 0 {
        return Err(refuse_bulk("a size that is not a multiple of 16 bytes"));
    }
    check_bulk_alignment((dst, de), (src, se))?;
    let (be, _) = check_place(k, bar, sc)?;
    if elem_bits(be) != 64 {
        return Err(refuse_bulk("a barrier whose elements are not 64 bits"));
    }
    Ok(())
}

/// A sub-byte destination or source of a `CopyBulk` starts on a whole byte.
fn check_bulk_alignment(
    (dst, de): (&Place, ElementKind),
    (src, se): (&Place, ElementKind),
) -> Result<(), KernelError> {
    super::async_copy::check_subbyte_dst_aligned(
        dst,
        de,
        "a CopyBulk into a sub-byte Shared allocation at an index that is not a whole byte",
    )?;
    super::async_copy::check_subbyte_src_aligned(
        src,
        se,
        "a CopyBulk from a sub-byte global buffer at an index that is not a whole byte",
    )
}

/// Check a `Stmt::PrefetchBulk`: a readable global buffer place and a size that is a multiple of 16 bytes.
pub(super) fn check_prefetch_bulk(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::PrefetchBulk { src, elems } = st else {
        unreachable!("check_prefetch_bulk is called for a PrefetchBulk");
    };
    let Place::Logical { buffer, .. } = src else {
        return Err(refuse_bulk("a source that is not a global buffer place"));
    };
    let (se, role) = check_place(k, src, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    if (elem_bits(se) * *elems as usize) % 128 != 0 || *elems == 0 {
        return Err(refuse_bulk("a size that is not a multiple of 16 bytes"));
    }
    Ok(())
}

/// Check a `Stmt::Prefetch`: a readable global buffer element. Every level of `PrefetchLevel` is a form PTX lists.
pub(super) fn check_prefetch(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Prefetch { src, .. } = st else {
        unreachable!("check_prefetch is called for a Prefetch");
    };
    let Place::Logical { buffer, .. } = src else {
        return Err(refuse_bulk(
            "a prefetch of a place that is not a global buffer element",
        ));
    };
    let (_, role) = check_place(k, src, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    Ok(())
}

/// Check a `Stmt::CopyBulkStore`: a `Shared` source, a writable global destination of the same element type, and a size
/// that is a multiple of 16 bytes.
pub(super) fn check_copy_bulk_store(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::CopyBulkStore { dst, src, elems } = st else {
        unreachable!("check_copy_bulk_store is called for a CopyBulkStore");
    };
    let shared = matches!(src, Place::Alloc { alloc, .. }
        if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared));
    if !shared {
        return Err(refuse_bulk(
            "a source that is not a Shared allocation place",
        ));
    }
    let (Place::Logical { buffer, .. } | Place::Peer { buffer, .. }) = dst else {
        return Err(refuse_bulk(
            "a destination that is not a global buffer place",
        ));
    };
    let (se, _) = check_place(k, src, sc)?;
    let (de, role) = check_place(k, dst, sc)?;
    if !role.writes() {
        return Err(KernelError::WriteToReadOnly { buffer: *buffer });
    }
    if de != se {
        return Err(KernelError::TypeMismatch {
            what: "a CopyBulkStore destination and source element type",
        });
    }
    if *elems == 0 || (elem_bits(de) * *elems as usize) % 128 != 0 {
        return Err(refuse_bulk("a size that is not a multiple of 16 bytes"));
    }
    Ok(())
}

/// Check a `Stmt::CopyUnpack`: a `Shared` `U8` destination, a readable global `F4E2M1` source, at least one group, and a
/// `Shared` 64-bit barrier.
pub(super) fn check_copy_unpack(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::CopyUnpack {
        dst,
        src,
        groups,
        bar,
    } = st
    else {
        unreachable!("check_copy_unpack is called for a CopyUnpack");
    };
    let shared = |p: &Place| {
        matches!(p, Place::Alloc { alloc, .. }
            if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared))
    };
    if !shared(dst) || !shared(bar) {
        return Err(refuse_bulk(
            "a destination or barrier that is not a Shared allocation place",
        ));
    }
    let Place::Logical { buffer, .. } = src else {
        return Err(refuse_bulk("a source that is not a global buffer place"));
    };
    let (de, _) = check_place(k, dst, sc)?;
    let (se, role) = check_place(k, src, sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    if de != ElementKind::U8 {
        return Err(refuse_bulk(
            "a destination that is not a byte (U8) allocation",
        ));
    }
    if se != ElementKind::F4E2M1 {
        return Err(refuse_bulk(
            "a source that is not F4E2M1 (FP6 buffers have no KISS packing pin yet)",
        ));
    }
    if *groups == 0 {
        return Err(refuse_bulk("a copy of no groups"));
    }
    let (be, _) = check_place(k, bar, sc)?;
    if elem_bits(be) != 64 {
        return Err(refuse_bulk("a barrier whose elements are not 64 bits"));
    }
    Ok(())
}

pub(super) fn is_u32(k: &KernelFn, e: &ScalarExpr, sc: &Scope) -> Result<bool, KernelError> {
    Ok(matches!(
        check_expr(k, e, sc)?,
        Ty::Scalar(ElementKind::U32)
    ))
}

pub(super) fn names_clusters(k: &KernelFn) -> Result<bool, KernelError> {
    match k.launch.as_ref() {
        Some(launch) => Ok(launch.cluster.is_some()),
        None => Err(KernelError::ExecWithoutLaunch),
    }
}

/// Check a `Stmt::MbarCluster` (ROADMAP U93): the barrier rules of the local statements, a launch that names clusters,
/// `U32` byte counts and mask, and an integer rank.
pub(super) fn check_mbar_cluster(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::MbarCluster { bar, op, target } = st else {
        unreachable!("check_mbar_cluster is called for an MbarCluster");
    };
    if !names_clusters(k)? {
        return Err(refuse(
            "an operation on other blocks in a launch that does not name clusters",
        ));
    }
    check_mbar(
        k,
        &Stmt::MbarArrive {
            bar: bar.clone(),
            tx: None,
        },
        sc,
    )?;
    let bytes = match op {
        MbarClusterOp::Arrive { tx } => tx.as_ref(),
        MbarClusterOp::ExpectTx { bytes } | MbarClusterOp::CompleteTx { bytes } => Some(bytes),
    };
    // `map` and `transpose` rather than a let chain, which Rust 1.85 does not accept.
    if bytes.map(|b| is_u32(k, b, sc)).transpose()? == Some(false) {
        return Err(refuse("a transaction count that is not U32"));
    }
    match target {
        MbarClusterTarget::Mask(mask) if !is_u32(k, mask, sc)? => {
            Err(refuse("a multicast mask that is not U32"))
        }
        MbarClusterTarget::Block(rank) if !matches!(check_expr(k, rank, sc)?, Ty::Scalar(t) if types::int_range(t).is_some()) => {
            Err(refuse("a block rank that is not an integer"))
        }
        _ => Ok(()),
    }
}

/// Check a `Stmt::CopyBulkMulticast` (ROADMAP U93): the rules of `CopyBulk`, a launch that names clusters, and a `U32`
/// mask.
pub(super) fn check_copy_bulk_multicast(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::CopyBulkMulticast {
        dst,
        src,
        elems,
        bar,
        cta_mask,
        ..
    } = st
    else {
        unreachable!("check_copy_bulk_multicast is called for a CopyBulkMulticast");
    };
    if !names_clusters(k)? {
        return Err(refuse_bulk(
            "a multicast copy in a launch that does not name clusters",
        ));
    }
    check_copy_bulk(
        k,
        &Stmt::CopyBulk {
            dst: dst.clone(),
            src: src.clone(),
            elems: *elems,
            bar: bar.clone(),
        },
        sc,
    )?;
    if !is_u32(k, cta_mask, sc)? {
        return Err(refuse_bulk("a multicast mask that is not U32"));
    }
    Ok(())
}

/// Check an `mbarrier` statement.
pub(super) fn check_mbar(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let (bar, operands): (&Place, Vec<&ScalarExpr>) = match st {
        Stmt::MbarInit { bar, count } => (bar, vec![count]),
        Stmt::MbarArrive { bar, tx } => (bar, tx.iter().collect()),
        Stmt::Tcgen05Commit { bar }
        | Stmt::MbarArriveDrop { bar }
        | Stmt::AsyncCopyArrive { bar, .. }
        | Stmt::MbarInval { bar } => (bar, vec![]),
        Stmt::MbarCompleteTx { bar, bytes } => (bar, vec![bytes]),
        Stmt::MbarWait { bar, parity } | Stmt::MbarTestWait { bar, parity, .. } => {
            (bar, vec![parity])
        }
        Stmt::MbarExpectTx { bar, bytes } => (bar, vec![bytes]),
        _ => unreachable!("check_mbar is called for an mbarrier statement"),
    };
    let Place::Alloc { alloc, .. } = bar else {
        return Err(refuse("a barrier that is not a Shared allocation place"));
    };
    if k.allocs
        .get(*alloc as usize)
        .is_none_or(|a| a.space != MemorySpace::Shared)
    {
        return Err(refuse("a barrier that is not a Shared allocation place"));
    }
    let (elem, _) = check_place(k, bar, sc)?;
    if elem_bits(elem) != 64 {
        return Err(refuse("a barrier whose elements are not 64 bits"));
    }
    for e in operands {
        let int = matches!(check_expr(k, e, sc)?, Ty::Scalar(t) if types::int_range(t).is_some());
        if !int {
            return Err(refuse("an mbarrier operand that is not an integer"));
        }
    }
    Ok(())
}
