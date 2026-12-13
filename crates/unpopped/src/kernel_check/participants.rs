// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the synchronizations whose participants a thread names (`Stmt::MaskedSync`,
//! `Stmt::MaskedCollective`) and for the split cluster barrier (`BarrierKind::ClusterArrive` / `ClusterWait`).
//!
//! A member mask is a `U32`, so the subgroup has at most 32 lanes. A split cluster barrier is paired by the text: each
//! arrive is followed, later in the same block of statements, by one wait, and between the two there is no other
//! synchronization that spans blocks and no statement that leaves the pair.

use unpopped_vocab::ElementKind;

use super::collective::{VALUE_TYPES, fold_op, lane_operand, value_type};
use super::{ExternSig, Scope, check_expr, declare};
use crate::exec::Scope as ExecScope;
use crate::ir::ScalarExpr;
use crate::kernel::{BarrierKind, Block, CollectiveKind, KernelError, KernelFn, Stmt};
use crate::types::Ty;

fn refuse(what: &'static str) -> KernelError {
    KernelError::ParticipantsUnsupported { what }
}

/// A launch with subgroups of at most 32 lanes, and a `U32` mask.
fn members_ok(k: &KernelFn, members: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if launch.subgroup.is_some_and(|s| s.max > 32) {
        return Err(refuse(
            "a member mask over a subgroup of more than 32 lanes",
        ));
    }
    if check_expr(k, members, sc)? != Ty::Scalar(ElementKind::U32) {
        return Err(KernelError::TypeMismatch {
            what: "a member mask (it is a U32)",
        });
    }
    Ok(())
}

pub(super) fn check_masked_sync(
    k: &KernelFn,
    members: &ScalarExpr,
    sc: &Scope,
) -> Result<(), KernelError> {
    members_ok(k, members, sc)
}

/// Check a `Stmt::MaskedCollective` and declare its result local.
pub(super) fn check_masked_collective(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::MaskedCollective {
        kind,
        value,
        result,
        members,
    } = st
    else {
        unreachable!("check_masked_collective is called for a MaskedCollective");
    };
    members_ok(k, members, sc)?;
    let Ty::Scalar(t) = check_expr(k, value, sc)? else {
        return Err(refuse("a packed collective value"));
    };
    if !value_type(t) {
        return Err(refuse(VALUE_TYPES));
    }
    match kind {
        CollectiveKind::Shuffle { operand, .. } => lane_operand(k, operand, sc)?,
        CollectiveKind::Broadcast { lane } => lane_operand(k, lane, sc)?,
        CollectiveKind::Reduce(op) | CollectiveKind::Scan { op, .. } => fold_op(*op, t)?,
        CollectiveKind::Vote(_)
        | CollectiveKind::MatchAny
        | CollectiveKind::MatchAll
        | CollectiveKind::TransposeM8N8
        | CollectiveKind::Sort { .. }
        | CollectiveKind::ReduceWith { .. }
        | CollectiveKind::ScanWith { .. } => {
            return Err(refuse(
                "a masked collective other than Shuffle, Reduce, Scan and Broadcast",
            ));
        }
    }
    declare(k, *result, Ty::Scalar(t), sc, declared_here)
}

/// Every split cluster barrier in `b`, at any depth, is paired within its own block of statements.
pub(super) fn check_split_cluster(
    b: &Block,
    barrier_callees: &[bool],
    externs: &[ExternSig],
) -> Result<(), KernelError> {
    let mut arrived = false;
    for st in &b.0 {
        match st {
            Stmt::Barrier {
                kind: BarrierKind::ClusterArrive { .. },
                ..
            } => {
                if arrived {
                    return Err(refuse("a second cluster arrive before the wait"));
                }
                arrived = true;
            }
            Stmt::Barrier {
                kind: BarrierKind::ClusterWait,
                ..
            } => {
                if !arrived {
                    return Err(refuse(
                        "a cluster wait with no arrive before it in its block of statements",
                    ));
                }
                arrived = false;
            }
            _ => {
                if arrived && breaks_pair(st, false, barrier_callees, externs) {
                    return Err(refuse(
                        "a cross-block synchronization, or a way out, between a cluster arrive and its wait",
                    ));
                }
                check_nested(st, barrier_callees, externs)?;
            }
        }
    }
    if arrived {
        return Err(refuse(
            "a cluster arrive with no wait after it in its block of statements",
        ));
    }
    Ok(())
}

/// [`check_split_cluster`] of each block of statements `st` holds.
fn check_nested(
    st: &Stmt,
    barrier_callees: &[bool],
    externs: &[ExternSig],
) -> Result<(), KernelError> {
    match st {
        Stmt::If { then, els, .. } => {
            check_split_cluster(then, barrier_callees, externs)?;
            check_split_cluster(els, barrier_callees, externs)
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => {
            check_split_cluster(body, barrier_callees, externs)
        }
        _ => Ok(()),
    }
}

/// Whether `st` may not stand between an arrive and its wait. `in_loop`: a loop inside the pair encloses it, so a
/// `Break` or `Continue` stays inside.
fn breaks_pair(st: &Stmt, in_loop: bool, barrier_callees: &[bool], externs: &[ExternSig]) -> bool {
    let any = |b: &Block, in_loop: bool| {
        b.0.iter()
            .any(|s| breaks_pair(s, in_loop, barrier_callees, externs))
    };
    let spans_blocks = |s: &ExecScope| {
        matches!(
            s,
            ExecScope::Cluster | ExecScope::Device | ExecScope::System
        )
    };
    match st {
        Stmt::Return => true,
        Stmt::Break | Stmt::Continue => !in_loop,
        Stmt::Barrier { scope, .. } | Stmt::Collective { scope, .. } => spans_blocks(scope),
        Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => barrier_callees
            .get(*callee as usize)
            .copied()
            .unwrap_or(false),
        Stmt::ExternCall { decl, .. } => externs
            .get(*decl as usize)
            .is_some_and(|e| e.sync.is_some()),
        Stmt::If { then, els, .. } => any(then, in_loop) || any(els, in_loop),
        Stmt::For { body, .. } | Stmt::While { body, .. } => any(body, true),
        _ => false,
    }
}
