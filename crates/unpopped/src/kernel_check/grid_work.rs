// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the statements by which the blocks of a grid share work and registers: `Stmt::StreamKShare`,
//! `Stmt::WorkRequest` and `Stmt::GridRegisters`. Each needs a launch. Uniform control is `kernel_uniform`'s rule.

use unpopped_vocab::ElementKind;

use super::{Scope, check_expr, declare};
use crate::ir::ScalarExpr;
use crate::kernel::{GridRegisterOp, KernelError, KernelFn, Stmt};
use crate::types::Ty;

const U32: Ty = Ty::Scalar(ElementKind::U32);

fn u32_operand(k: &KernelFn, e: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    if check_expr(k, e, sc)? != U32 {
        return Err(KernelError::TypeMismatch {
            what: "a stream-K tile or step count (it is a U32)",
        });
    }
    Ok(())
}

/// Check one of the three statements and declare the locals it defines.
pub(super) fn check(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    let results = match st {
        Stmt::StreamKShare {
            tiles,
            iters_per_tile,
            first,
            count,
        } => {
            u32_operand(k, tiles, sc)?;
            u32_operand(k, iters_per_tile, sc)?;
            vec![*first, *count]
        }
        Stmt::WorkRequest { granted, block } => vec![*granted, block[0], block[1], block[2]],
        Stmt::GridRegisters {
            op,
            regs_per_thread,
        } => {
            if !(8..=232).contains(regs_per_thread) || regs_per_thread % 8 != 0 {
                return Err(KernelError::GridWorkUnsupported {
                    what: "a register count that is not a multiple of 8 from 8 to 232",
                });
            }
            match op {
                GridRegisterOp::Take { granted } => vec![*granted],
                GridRegisterOp::Give => vec![],
            }
        }
        _ => unreachable!("grid_work::check is called for its three statements only"),
    };
    for local in results {
        declare(k, local, U32, sc, declared_here)?;
    }
    Ok(())
}
