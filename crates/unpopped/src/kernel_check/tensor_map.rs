// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the tensor-map statements (`Stmt::CopyTensor`, `Stmt::PrefetchTensor`,
//! `Stmt::CopyTensorStore`, `Stmt::TensorMapReplace`, `Stmt::TensorMapFence`, `Stmt::TensorMapCopyFence`; ROADMAP
//! U82). The tensor map is opaque, so what is checked is what the kernel itself states: where the map is, which buffer
//! it describes, one to five integer coordinates, for a copy a `Shared` side of the buffer's element type, that a new
//! map value has its field's width or range, and that a fence names a scope PTX has.

use super::{Scope, check_expr, check_place, scope_ok};
use crate::exec::{MemorySpace, Scope as ExecScope};
use crate::ir::ScalarExpr;
use crate::kernel::{
    AtomicOp, BufferRole, KernelError, KernelFn, L2Policy, ParamKind, Place, Stmt, TensorMapField,
};
use crate::types::{self, Ty, elem_bits};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::BulkCopyUnsupported { what }
}

/// Where a tensor map lives.
enum Map {
    Global(BufferRole),
    Shared,
}

/// Check a tensor-map statement.
pub(super) fn check_tensor_map(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    match st {
        Stmt::CopyTensor { .. } => check_load(k, st, sc),
        Stmt::CopyTensorMulticast { .. } => check_copy_tensor_multicast(k, st, sc),
        Stmt::PrefetchTensor {
            src,
            map,
            coords,
            l2,
        } => {
            check_l2(k, l2.as_ref(), sc)?;
            if !check_tensor(k, *src, map, coords, sc)?.1.reads() {
                return Err(KernelError::ReadFromWriteOnly { buffer: *src });
            }
            Ok(())
        }
        Stmt::CopyTensorStore { .. } => check_store(k, st, sc),
        Stmt::GatherTensor { .. } => check_gather(k, st, sc),
        Stmt::ScatterTensor { .. } => check_scatter(k, st, sc),
        Stmt::TensorMapReplace { map, field } => {
            if matches!(check_map(k, map, sc)?, Map::Global(role) if !role.writes()) {
                return Err(refuse("a change to a tensor map that is not writable"));
            }
            check_field(k, field, sc)
        }
        Stmt::TensorMapFence { scope, acquire } => {
            check_scope(k, *scope)?;
            match acquire {
                Some(map) if !matches!(check_map(k, map, sc)?, Map::Global(_)) => Err(refuse(
                    "an acquire of a tensor map that is not in a global buffer",
                )),
                _ => Ok(()),
            }
        }
        Stmt::TensorMapCopyFence { dst, src, scope } => {
            check_scope(k, *scope)?;
            check_copied_maps(k, dst, src, sc)
        }
        _ => unreachable!("check_tensor_map is called for a tensor-map statement"),
    }
}

/// The range form of a cache policy: a global buffer element as its base, and a first range no larger than the whole.
fn check_l2(k: &KernelFn, l2: Option<&L2Policy>, sc: &Scope) -> Result<(), KernelError> {
    let Some(L2Policy::Range {
        base,
        primary_bytes,
        total_bytes,
        ..
    }) = l2
    else {
        return Ok(());
    };
    if !matches!(base, Place::Logical { .. } | Place::Raw { .. }) {
        return Err(refuse(
            "a cache-policy range whose base is not a global buffer element",
        ));
    }
    check_place(k, base, sc)?;
    if primary_bytes > total_bytes {
        return Err(refuse(
            "a cache-policy range whose primary size is larger than its total size",
        ));
    }
    Ok(())
}

/// A `CopyTensor`: a readable tensor, a `Shared` destination of its element type and a barrier.
fn check_load(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::CopyTensor {
        dst,
        src,
        map,
        coords,
        bar,
        im2col_offsets,
        l2,
    } = st
    else {
        unreachable!("check_load is called for CopyTensor");
    };
    check_l2(k, l2.as_ref(), sc)?;
    let (elem, role) = check_tensor(k, *src, map, coords, sc)?;
    if !im2col_offsets.is_empty() {
        check_im2col(k, coords, im2col_offsets, sc)?;
    }
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *src });
    }
    if shared_elem(k, dst, sc)? != elem {
        return Err(KernelError::TypeMismatch {
            what: "a CopyTensor destination and source element type",
        });
    }
    if elem_bits(shared_elem(k, bar, sc)?) != 64 {
        return Err(refuse("a barrier whose elements are not 64 bits"));
    }
    Ok(())
}

/// A `CopyTensorMulticast`: the `CopyTensor` rules, a launch that names clusters and a `U32` mask.
pub(super) fn check_copy_tensor_multicast(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Stmt::CopyTensorMulticast {
        dst,
        src,
        map,
        coords,
        bar,
        im2col_offsets,
        l2,
        cta_mask,
        ..
    } = st
    else {
        unreachable!("check_copy_tensor_multicast is called for CopyTensorMulticast");
    };
    if !super::mbar::names_clusters(k)? {
        return Err(refuse(
            "a multicast tensor-map copy in a launch that does not name clusters",
        ));
    }
    check_load(
        k,
        &Stmt::CopyTensor {
            dst: dst.clone(),
            src: *src,
            map: map.clone(),
            coords: coords.clone(),
            bar: bar.clone(),
            im2col_offsets: im2col_offsets.clone(),
            l2: l2.clone(),
        },
        sc,
    )?;
    if !super::mbar::is_u32(k, cta_mask, sc)? {
        return Err(refuse("a multicast mask that is not U32"));
    }
    Ok(())
}

/// A `CopyTensorStore`: a writable tensor, a `Shared` source of its element type and, for a reduce, an operation that
/// type has.
fn check_store(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::CopyTensorStore {
        dst,
        map,
        coords,
        src,
        reduce,
        im2col,
        l2,
    } = st
    else {
        unreachable!("check_store is called for CopyTensorStore");
    };
    check_l2(k, l2.as_ref(), sc)?;
    let (elem, role) = check_tensor(k, *dst, map, coords, sc)?;
    if *im2col && coords.len() < 3 {
        return Err(refuse("an im2col tensor with fewer than three dimensions"));
    }
    if !role.writes() {
        return Err(refuse("a store into a buffer that is not writable"));
    }
    if shared_elem(k, src, sc)? != elem {
        return Err(KernelError::TypeMismatch {
            what: "a CopyTensorStore source and destination element type",
        });
    }
    if !reduce.is_none_or(|op| reduces(op, elem)) {
        return Err(refuse("a reduce operation the element type does not have"));
    }
    Ok(())
}

/// A `GatherTensor`: the `CopyTensor` rules over the column and four rows, which are five integer coordinates.
fn check_gather(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::GatherTensor {
        dst,
        src,
        map,
        col,
        rows,
        bar,
    } = st
    else {
        unreachable!("check_gather is called for GatherTensor");
    };
    let (elem, role) = check_tensor(k, *src, map, &four_rows(col, rows), sc)?;
    if !role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *src });
    }
    if shared_elem(k, dst, sc)? != elem {
        return Err(KernelError::TypeMismatch {
            what: "a GatherTensor destination and source element type",
        });
    }
    if elem_bits(shared_elem(k, bar, sc)?) != 64 {
        return Err(refuse("a barrier whose elements are not 64 bits"));
    }
    Ok(())
}

/// A `ScatterTensor`: the `CopyTensorStore` rules over the column and four rows, with no reduce.
fn check_scatter(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::ScatterTensor {
        dst,
        map,
        col,
        rows,
        src,
    } = st
    else {
        unreachable!("check_scatter is called for ScatterTensor");
    };
    let (elem, role) = check_tensor(k, *dst, map, &four_rows(col, rows), sc)?;
    if !role.writes() {
        return Err(refuse("a store into a buffer that is not writable"));
    }
    if shared_elem(k, src, sc)? != elem {
        return Err(KernelError::TypeMismatch {
            what: "a ScatterTensor source and destination element type",
        });
    }
    Ok(())
}

/// The column and the four rows of a four-row copy as one coordinate list.
fn four_rows(col: &ScalarExpr, rows: &[ScalarExpr; 4]) -> Vec<ScalarExpr> {
    std::iter::once(col).chain(rows).cloned().collect()
}

/// An im2col load: a tensor of at least three dimensions and one integer offset per spatial one.
fn check_im2col(
    k: &KernelFn,
    coords: &[ScalarExpr],
    offsets: &[ScalarExpr],
    sc: &Scope,
) -> Result<(), KernelError> {
    if coords.len() < 3 || offsets.len() != coords.len() - 2 {
        return Err(refuse(
            "an im2col copy without three to five dimensions and two fewer offsets",
        ));
    }
    for o in offsets {
        if !is_int(k, o, None, sc)? {
            return Err(refuse("an im2col offset that is not an integer"));
        }
    }
    Ok(())
}

/// Whether a tensor store can combine elements of type `elem` with `op`.
fn reduces(op: AtomicOp, elem: ElementKind) -> bool {
    match op {
        AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => true,
        AtomicOp::And | AtomicOp::Or | AtomicOp::Xor => types::int_range(elem).is_some(),
        AtomicOp::Inc | AtomicOp::Dec => elem == ElementKind::U32,
        AtomicOp::Exchange | AtomicOp::AddFtz => false,
    }
}

/// The element type of `p`, which must be a `Shared` allocation place.
fn shared_elem(k: &KernelFn, p: &Place, sc: &Scope) -> Result<ElementKind, KernelError> {
    let shared = matches!(p, Place::Alloc { alloc, .. }
        if k.allocs.get(*alloc as usize).is_some_and(|a| a.space == MemorySpace::Shared));
    if !shared {
        return Err(refuse(
            "a destination or barrier that is not a Shared allocation place",
        ));
    }
    Ok(check_place(k, p, sc)?.0)
}

/// Check the map, the coordinates and the described buffer; the buffer's element type and role. A copy takes its map
/// from a global buffer.
fn check_tensor(
    k: &KernelFn,
    src: u32,
    map: &Place,
    coords: &[ScalarExpr],
    sc: &Scope,
) -> Result<(ElementKind, BufferRole), KernelError> {
    let (Place::Logical { buffer, .. }, Map::Global(map_role)) = (map, check_map(k, map, sc)?)
    else {
        return Err(refuse("a tensor map that is not a global buffer place"));
    };
    if !map_role.reads() {
        return Err(KernelError::ReadFromWriteOnly { buffer: *buffer });
    }
    if !(1..=5).contains(&coords.len()) {
        return Err(refuse("a tile with no coordinate or more than five"));
    }
    for c in coords {
        if !is_int(k, c, None, sc)? {
            return Err(refuse("a tile coordinate that is not an integer"));
        }
    }
    let Some(ParamKind::Buffer { elem, role, .. }) = k.params.get(src as usize).map(|p| &p.kind)
    else {
        return Err(refuse("a described tensor that is not a buffer parameter"));
    };
    Ok((*elem, *role))
}

/// The two maps of a `TensorMapCopyFence`: from a `Shared` array into a writable global buffer.
fn check_copied_maps(
    k: &KernelFn,
    dst: &Place,
    src: &Place,
    sc: &Scope,
) -> Result<(), KernelError> {
    if !matches!(check_map(k, dst, sc)?, Map::Global(role) if role.writes()) {
        return Err(refuse(
            "a destination map that is not in a writable global buffer",
        ));
    }
    if !matches!(check_map(k, src, sc)?, Map::Shared) {
        return Err(refuse("a source map that is not in a Shared array"));
    }
    Ok(())
}

/// The scopes PTX gives these fences: `.cta`, `.cluster`, `.gpu` and `.sys`.
fn check_scope(k: &KernelFn, scope: ExecScope) -> Result<(), KernelError> {
    let named = matches!(
        scope,
        ExecScope::Block | ExecScope::Cluster | ExecScope::Device | ExecScope::System
    );
    if named && scope_ok(k, scope) {
        return Ok(());
    }
    Err(KernelError::SyncUnsupported {
        what: "a tensor-map fence scope other than Block, Device, or Cluster or System with such a launch",
    })
}

/// A tensor map is a place of 64-bit elements in a global buffer or a `Shared` array.
fn check_map(k: &KernelFn, map: &Place, sc: &Scope) -> Result<Map, KernelError> {
    let shared = match map {
        Place::Logical { .. } => false,
        Place::Alloc { alloc, .. }
            if k.allocs
                .get(*alloc as usize)
                .is_some_and(|a| a.space == MemorySpace::Shared) =>
        {
            true
        }
        _ => {
            return Err(refuse(
                "a tensor map that is not a global buffer place or a Shared array place",
            ));
        }
    };
    let (elem, role) = check_place(k, map, sc)?;
    if elem_bits(elem) != 64 {
        return Err(refuse("a tensor map whose elements are not 64 bits"));
    }
    Ok(if shared {
        Map::Shared
    } else {
        Map::Global(role)
    })
}

fn is_int(
    k: &KernelFn,
    e: &ScalarExpr,
    bits: Option<usize>,
    sc: &Scope,
) -> Result<bool, KernelError> {
    Ok(matches!(check_expr(k, e, sc)?, Ty::Scalar(t)
        if types::int_range(t).is_some() && bits.is_none_or(|b| elem_bits(t) == b)))
}

/// The new value of a tensor-map field: its width for a run-time one, its range for an immediate.
fn check_field(k: &KernelFn, field: &TensorMapField, sc: &Scope) -> Result<(), KernelError> {
    use TensorMapField as F;
    match field {
        F::Rank(value) => check_value(k, (0, value), 32, sc),
        F::BoxDim { ord, value }
        | F::GlobalDim { ord, value }
        | F::ElementStride { ord, value } => check_value(k, (*ord, value), 32, sc),
        F::GlobalStride { ord, value } => check_value(k, (*ord, value), 64, sc),
        F::GlobalAddress { buffer, offset } => check_address(k, *buffer, offset, sc),
        F::ElemType(v) => immediate(*v, 15),
        F::InterleaveLayout(v) => immediate(*v, 2),
        F::SwizzleMode(v) => immediate(*v, 4),
        F::SwizzleAtomicity(v) => immediate(*v, 3),
        F::FillMode(v) => immediate(*v, 1),
    }
}

fn check_value(
    k: &KernelFn,
    (ord, value): (u8, &ScalarExpr),
    bits: usize,
    sc: &Scope,
) -> Result<(), KernelError> {
    if ord > 4 {
        return Err(refuse("a tensor-map dimension above 4"));
    }
    if !is_int(k, value, Some(bits), sc)? {
        return Err(refuse(
            "a tensor-map value that is not an integer of the field's width",
        ));
    }
    Ok(())
}

fn check_address(
    k: &KernelFn,
    buffer: u32,
    offset: &ScalarExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    let param = k.params.get(buffer as usize).map(|p| &p.kind);
    if !matches!(param, Some(ParamKind::Buffer { .. })) {
        return Err(refuse(
            "a tensor-map address that is not a buffer parameter",
        ));
    }
    if !is_int(k, offset, None, sc)? {
        return Err(refuse("a tensor-map address offset that is not an integer"));
    }
    Ok(())
}

fn immediate(v: u8, max: u8) -> Result<(), KernelError> {
    if v > max {
        return Err(refuse("a tensor-map immediate the field does not have"));
    }
    Ok(())
}
