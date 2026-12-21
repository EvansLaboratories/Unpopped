// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::Sample`.

use super::{Scope, check_expr, declare};
use crate::kernel::{BufferRole, ImageQueryKind, KernelError, KernelFn, ParamKind, Stmt};
use crate::types::{Ty, int_range};
use unpopped_vocab::ElementKind;

pub(super) fn check_sample(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::Sample {
        local,
        buffer,
        coords,
        layer,
        ..
    } = st
    else {
        unreachable!("called for a Sample");
    };
    let bad = |what| Err(KernelError::TypeMismatch { what });
    let f32_ty = Ty::Scalar(ElementKind::F32);
    let Some(ParamKind::Buffer {
        elem,
        role: BufferRole::Read,
        rank: Some(rank @ 1..=3),
    }) = k.params.get(*buffer as usize).map(|p| &p.kind)
    else {
        return bad("a Sample of other than a Read buffer parameter of rank 1 to 3");
    };
    if !widens_exactly(*elem) {
        return bad("a Sample of an element other than F32, F16, Bf16, FP8, I8, U8, I16 or U16");
    }
    let layers = usize::from(layer.is_some());
    if layer.is_some() && coords.is_empty() {
        return bad("a layered Sample with no coordinate to filter");
    }
    if coords.len() + layers != usize::from(*rank) {
        return bad("a Sample with a coordinate count other than the buffer's rank");
    }
    if let Some(l) = layer {
        match check_expr(k, l, sc)? {
            Ty::Scalar(t) if int_range(t).is_some() => {}
            _ => return bad("a Sample layer that is not an integer"),
        }
    }
    for c in coords {
        if check_expr(k, c, sc)? != f32_ty {
            return bad("a Sample coordinate other than F32");
        }
    }
    declare(k, *local, f32_ty, sc, declared_here)
}

/// Check a `Stmt::SurfaceStore`: a writable buffer parameter of rank 1 to 3, integer coordinates (one per dimension, a layer
/// counting as the first), and one, two or four values of the buffer's element type.
pub(super) fn check_surface_store(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
) -> Result<(), KernelError> {
    let Stmt::SurfaceStore {
        buffer,
        coords,
        layer,
        value,
        ..
    } = st
    else {
        unreachable!("called for a SurfaceStore");
    };
    let bad = |what| Err(KernelError::TypeMismatch { what });
    let Some(ParamKind::Buffer {
        elem,
        role: BufferRole::Write | BufferRole::ReadWrite,
        rank: Some(rank @ 1..=3),
    }) = k.params.get(*buffer as usize).map(|p| &p.kind)
    else {
        return bad("a SurfaceStore to other than a writable buffer parameter of rank 1 to 3");
    };
    if coords.len() + usize::from(layer.is_some()) != usize::from(*rank) {
        return bad("a SurfaceStore with a coordinate count other than the buffer's rank");
    }
    if layer.is_some() && coords.is_empty() {
        return bad("a layered SurfaceStore with no coordinate");
    }
    for c in layer.iter().chain(coords) {
        match check_expr(k, c, sc)? {
            Ty::Scalar(t) if int_range(t).is_some() => {}
            _ => return bad("a SurfaceStore coordinate that is not an integer"),
        }
    }
    if !matches!(value.len(), 1 | 2 | 4) {
        return bad("a SurfaceStore of other than one, two or four values");
    }
    for v in value {
        if check_expr(k, v, sc)? != Ty::Scalar(*elem) {
            return bad("a SurfaceStore value other than the buffer's element type");
        }
    }
    Ok(())
}

/// Check a `Stmt::ImageQuery`: a buffer parameter that can be read, an axis inside its rank, and a fresh `U32` local.
pub(super) fn check_image_query(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::ImageQuery {
        local,
        buffer,
        query,
    } = st
    else {
        unreachable!("called for an ImageQuery");
    };
    let Some(ParamKind::Buffer {
        role: BufferRole::Read | BufferRole::ReadWrite,
        rank: Some(rank @ 1..),
        ..
    }) = k.params.get(*buffer as usize).map(|p| &p.kind)
    else {
        return Err(KernelError::TypeMismatch {
            what: "an ImageQuery of other than a readable buffer parameter of known rank",
        });
    };
    if let ImageQueryKind::Size(axis) = query {
        if axis >= rank {
            return Err(KernelError::TypeMismatch {
                what: "an ImageQuery axis at or past the buffer's rank",
            });
        }
    }
    declare(k, *local, Ty::Scalar(ElementKind::U32), sc, declared_here)
}

/// The elements a texel may be: each widens to `F32` with no rounding, so the filter's weights act on the texel's own value.
fn widens_exactly(elem: ElementKind) -> bool {
    matches!(
        elem,
        ElementKind::F32
            | ElementKind::F16
            | ElementKind::Bf16
            | ElementKind::Fp8E4M3FN
            | ElementKind::Fp8E5M2
            | ElementKind::I8
            | ElementKind::U8
            | ElementKind::I16
            | ElementKind::U16
    )
}
