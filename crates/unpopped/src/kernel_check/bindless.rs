// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::BindlessLoad` and `Stmt::BindlessStore`.

use super::{Scope, check_expr, check_load_elem, check_store, declare};
use crate::ir::ScalarExpr;
use crate::kernel::{KernelError, KernelFn, ParamKind, Place, Stmt};
use crate::types::Ty;
use unpopped_vocab::ElementKind;

fn bad(what: &'static str) -> KernelError {
    KernelError::TypeMismatch { what }
}

/// The handle is a `U32`, and the table names buffer parameters of one element type and the rank `coords` has.
fn check_table(
    k: &KernelFn,
    table: &[u32],
    handle: &ScalarExpr,
    coords: &[ScalarExpr],
    sc: &Scope,
) -> Result<(), KernelError> {
    if check_expr(k, handle, sc)? != Ty::Scalar(ElementKind::U32) {
        return Err(bad("a bindless handle other than U32"));
    }
    let mut first = None;
    for &b in table {
        let Some(ParamKind::Buffer {
            elem,
            rank: Some(rank),
            ..
        }) = k.params.get(b as usize).map(|p| &p.kind)
        else {
            return Err(bad(
                "a bindless table entry other than a buffer parameter with a stated rank",
            ));
        };
        if usize::from(*rank) != coords.len() {
            return Err(bad(
                "a bindless access with a coordinate count other than the buffers' rank",
            ));
        }
        if *first.get_or_insert(*elem) != *elem {
            return Err(bad("a bindless table of more than one element type"));
        }
    }
    first
        .map(|_| ())
        .ok_or_else(|| bad("an empty bindless table"))
}

fn element(buffer: u32, coords: &[ScalarExpr]) -> Place {
    Place::Logical {
        buffer,
        coords: coords.to_vec(),
    }
}

pub(super) fn check_bindless(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    match st {
        Stmt::BindlessLoad {
            local,
            table,
            handle,
            coords,
            ..
        } => {
            check_table(k, table, handle, coords, sc)?;
            let mut elem = None;
            for &b in table {
                elem = Some(check_load_elem(k, &element(b, coords), sc)?);
            }
            let elem = elem.ok_or_else(|| bad("an empty bindless table"))?;
            declare(k, *local, Ty::Scalar(elem), sc, declared_here)
        }
        Stmt::BindlessStore {
            table,
            handle,
            coords,
            value,
            ..
        } => {
            check_table(k, table, handle, coords, sc)?;
            if !matches!(check_expr(k, value, sc)?, Ty::Scalar(_)) {
                return Err(bad("a packed value in a bindless store"));
            }
            table
                .iter()
                .try_for_each(|&b| check_store(k, &element(b, coords), value, sc))
        }
        _ => unreachable!("called for a bindless statement"),
    }
}
