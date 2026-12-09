// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::MatVec` and `Stmt::OuterAccumulate`.

use super::{AtomicSite, Scope, check_atomic_site, check_place};
use crate::exec::Scope as ExecScope;
use crate::kernel::{KernelError, KernelFn, Place, Stmt};
use unpopped_vocab::ElementKind;

/// The largest `rows` or `cols`.
const MAX_SIDE: u32 = 1024;

pub(super) fn check_matvec(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    match st {
        Stmt::MatVec {
            out,
            matrix,
            input,
            bias,
            rows,
            cols,
        } => {
            sides(*rows, *cols)?;
            run(k, out, sc, true)?;
            for p in [Some(matrix), Some(input), bias.as_ref()]
                .into_iter()
                .flatten()
            {
                run(k, p, sc, false)?;
            }
        }
        Stmt::OuterAccumulate {
            matrix,
            row,
            col,
            rows,
            cols,
        } => {
            sides(*rows, *cols)?;
            run(k, row, sc, false)?;
            run(k, col, sc, false)?;
            shape(matrix)?;
            let site = AtomicSite {
                scope: ExecScope::Device,
                old: None,
            };
            f32_only(check_atomic_site(k, matrix, site, sc)?)?;
        }
        _ => unreachable!("check_matvec is called for the two matrix-vector statements"),
    }
    Ok(())
}

fn bad(what: &'static str) -> KernelError {
    KernelError::TypeMismatch { what }
}

fn sides(rows: u32, cols: u32) -> Result<(), KernelError> {
    let ok = |n| (1..=MAX_SIDE).contains(&n);
    if ok(rows) && ok(cols) {
        Ok(())
    } else {
        Err(bad("a matrix-vector side outside 1..=1024"))
    }
}

/// A place that can start a run of consecutive elements.
fn shape(p: &Place) -> Result<(), KernelError> {
    match p {
        Place::Alloc { .. } => Ok(()),
        Place::Logical { coords, .. } if coords.len() == 1 => Ok(()),
        _ => Err(bad(
            "a matrix-vector place that is not an allocation or rank-1 buffer element",
        )),
    }
}

fn f32_only(e: ElementKind) -> Result<(), KernelError> {
    if e == ElementKind::F32 {
        Ok(())
    } else {
        Err(bad("a matrix-vector element other than F32"))
    }
}

fn run(k: &KernelFn, p: &Place, sc: &Scope, written: bool) -> Result<(), KernelError> {
    shape(p)?;
    let (elem, role) = check_place(k, p, sc)?;
    if written && !role.writes() {
        return Err(bad("a matrix-vector result that is not writable"));
    }
    if !written && !role.reads() {
        return Err(bad("a matrix-vector operand that is not readable"));
    }
    f32_only(elem)
}
