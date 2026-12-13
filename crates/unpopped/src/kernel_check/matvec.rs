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
            let sum = pair(run(k, matrix, sc, false)?, run(k, input, sc, false)?)?;
            accumulator(run(k, out, sc, true)?, sum)?;
            if let Some(b) = bias {
                accumulator(run(k, b, sc, false)?, sum)?;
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
            let sum = pair(run(k, row, sc, false)?, run(k, col, sc, false)?)?;
            shape(matrix)?;
            let site = AtomicSite {
                scope: ExecScope::Device,
                old: None,
            };
            accumulator(check_atomic_site(k, matrix, site, sc)?, sum)?;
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

/// The element the sums of a product of `a` and `b` elements are kept in: `F32` for two floating-point factors, `I32`
/// for two 8-bit integers.
fn pair(a: ElementKind, b: ElementKind) -> Result<ElementKind, KernelError> {
    match (sum_of(a)?, sum_of(b)?) {
        (x, y) if x == y => Ok(x),
        _ => Err(bad("a matrix-vector product of a float and an integer")),
    }
}

fn sum_of(factor: ElementKind) -> Result<ElementKind, KernelError> {
    use ElementKind::{Bf16, F16, F32, Fp8E4M3FN, Fp8E5M2, I8, I32, U8};
    match factor {
        F32 | F16 | Bf16 | Fp8E4M3FN | Fp8E5M2 => Ok(F32),
        I8 | U8 => Ok(I32),
        _ => Err(bad(
            "a matrix-vector factor other than F32, F16, Bf16, FP8, I8 or U8",
        )),
    }
}

fn accumulator(found: ElementKind, sum: ElementKind) -> Result<(), KernelError> {
    if found == sum {
        Ok(())
    } else {
        Err(bad(
            "a matrix-vector result, bias or accumulator that is not F32 for float factors or I32 for integer ones",
        ))
    }
}

fn run(k: &KernelFn, p: &Place, sc: &Scope, written: bool) -> Result<ElementKind, KernelError> {
    shape(p)?;
    let (elem, role) = check_place(k, p, sc)?;
    if written && !role.writes() {
        return Err(bad("a matrix-vector result that is not writable"));
    }
    if !written && !role.reads() {
        return Err(bad("a matrix-vector operand that is not readable"));
    }
    Ok(elem)
}
