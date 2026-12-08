// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::Sample`.

use super::{Scope, check_expr, declare};
use crate::kernel::{BufferRole, KernelError, KernelFn, ParamKind, Stmt};
use crate::types::Ty;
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
        ..
    } = st
    else {
        unreachable!("called for a Sample");
    };
    let bad = |what| Err(KernelError::TypeMismatch { what });
    let f32_ty = Ty::Scalar(ElementKind::F32);
    let Some(ParamKind::Buffer {
        elem: ElementKind::F32,
        role: BufferRole::Read,
        rank: Some(rank @ (1 | 2)),
    }) = k.params.get(*buffer as usize).map(|p| &p.kind)
    else {
        return bad("a Sample of other than a Read F32 buffer parameter of rank 1 or 2");
    };
    if coords.len() != usize::from(*rank) {
        return bad("a Sample with a coordinate count other than the buffer's rank");
    }
    for c in coords {
        if check_expr(k, c, sc)? != f32_ty {
            return bad("a Sample coordinate other than F32");
        }
    }
    declare(k, *local, f32_ty, sc, declared_here)
}
