// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::Collective` (ROADMAP U5 P5, `docs/options-u5-collectives-and-richer-reductions.md`).
//!
//! A collective is a rendezvous of the threads of a `Subgroup` or `Block` in a launch. Its `value` is a numeric
//! scalar (an integer, `F16`, `Bf16`, `F32` or `F64`; a vote or match takes no half-precision value); its `result` local is declared by the statement and has the type of `value`,
//! except a vote, whose result is a `U32` (`1`/`0`, or the ballot mask). The ops a reduction or scan folds with are
//! `Sum`, `Max`, `Min` and, on integers, `And`, `Or`, `Xor`; an exclusive scan needs an identity, so it takes only
//! `Sum`, `And`, `Or` and `Xor`. A ballot is a subgroup operation.

use unpopped_vocab::ElementKind;

use super::{Scope, check_expr, declare, scope_ok, whole_warpgroups};
use crate::exec::Scope as ExecScope;
use crate::ir::{ReduceOp, ScalarExpr};
use crate::kernel::{CollectiveKind, KernelError, KernelFn, ParamKind, Stmt, VoteKind};
use crate::types::{self, Ty};

/// The scope a collective may run over: a Subgroup or a Block, a whole Warpgroup for a shuffle or broadcast only, a Cluster for a
/// reduction, scan or broadcast only.
fn check_collective_scope(
    k: &KernelFn,
    kind: &CollectiveKind,
    scope: ExecScope,
) -> Result<(), KernelError> {
    match scope {
        ExecScope::Subgroup | ExecScope::Block => {}
        ExecScope::Warpgroup if whole_warpgroups(k, scope) => {
            if !matches!(
                kind,
                CollectiveKind::Shuffle { .. } | CollectiveKind::Broadcast { .. }
            ) {
                return Err(refuse(
                    "a Warpgroup collective other than Shuffle and Broadcast",
                ));
            }
        }
        ExecScope::Cluster if scope_ok(k, scope) => {
            if !matches!(
                kind,
                CollectiveKind::Reduce(_)
                    | CollectiveKind::Scan { .. }
                    | CollectiveKind::Broadcast { .. }
            ) {
                return Err(refuse(
                    "a Cluster collective other than Reduce, Scan and Broadcast",
                ));
            }
        }
        _ => return Err(KernelError::BadBarrierScope),
    }
    Ok(())
}

/// The collective's value: a numeric scalar, and not a half-precision one under a vote or match. Returns its element type.
fn check_collective_value(
    k: &KernelFn,
    kind: &CollectiveKind,
    value: &ScalarExpr,
    sc: &mut Scope,
) -> Result<ElementKind, KernelError> {
    let Ty::Scalar(t) = check_expr(k, value, sc)? else {
        return Err(refuse("a packed collective value"));
    };
    if !value_type(t) {
        return Err(refuse(VALUE_TYPES));
    }
    if matches!(t, ElementKind::F16 | ElementKind::Bf16)
        && matches!(
            kind,
            CollectiveKind::Vote(_) | CollectiveKind::MatchAny | CollectiveKind::MatchAll
        )
    {
        return Err(refuse("a vote or match over a half-precision value"));
    }
    Ok(t)
}

/// Check a `Stmt::Collective` and declare its result local.
pub(super) fn check_collective(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::Collective {
        kind,
        value,
        result,
        scope,
    } = st
    else {
        unreachable!("check_collective is called for a Collective");
    };
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    check_collective_scope(k, kind, *scope)?;
    let t = check_collective_value(k, kind, value, sc)?;
    let result_ty = match kind {
        CollectiveKind::Shuffle { operand, .. } => lane_operand(k, operand, sc).map(|()| t)?,
        CollectiveKind::Broadcast { lane } => lane_operand(k, lane, sc).map(|()| t)?,
        CollectiveKind::Vote(v) => check_vote(*v, *scope).map(|()| ElementKind::U32)?,
        CollectiveKind::MatchAny | CollectiveKind::MatchAll => {
            if matches!(scope, ExecScope::Block) {
                return Err(refuse("a match over a Block (it is a Subgroup operation)"));
            }
            ElementKind::U32
        }
        CollectiveKind::Sort { .. } => t,
        CollectiveKind::TransposeM8N8 => {
            if !matches!(scope, ExecScope::Subgroup) || t != ElementKind::U32 {
                return Err(refuse(
                    "TransposeM8N8 takes a U32 (two 16-bit elements) over a Subgroup",
                ));
            }
            t
        }
        CollectiveKind::Reduce(op) => fold_op(*op, t).map(|()| t)?,
        CollectiveKind::Scan { op, .. } => fold_op(*op, t).map(|()| t)?,
        CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine } => {
            check_combine(sc, *combine, t).map(|()| t)?
        }
    };
    declare(k, *result, Ty::Scalar(result_ty), sc, declared_here)
}

/// A ballot (whole or one word of a wide one) is a subgroup operation, and a wide ballot has four words.
fn check_vote(v: VoteKind, scope: ExecScope) -> Result<(), KernelError> {
    if matches!(v, VoteKind::BallotWord(w) if w > 3) {
        return Err(refuse(
            "a ballot word past 3 (a wide ballot has four words)",
        ));
    }
    if matches!(v, VoteKind::Ballot | VoteKind::BallotWord(_)) && matches!(scope, ExecScope::Block)
    {
        return Err(refuse("a ballot over a Block (it is a Subgroup operation)"));
    }
    Ok(())
}

/// The function a combining collective names is a plain function `(a: T, b: T) -> T` of the module, with no barrier.
/// Alone (`check_kernel`) there is no module to resolve it in.
fn check_combine(sc: &Scope, callee: u32, t: ElementKind) -> Result<(), KernelError> {
    if sc.callees.is_empty() {
        return Err(KernelError::CallUnsupported {
            what: "a combining collective outside a module (check_module resolves its function)",
        });
    }
    let Some(sig) = sc.callees.get(callee as usize) else {
        return Err(KernelError::BadCallee { callee });
    };
    let scalar_t = |p: &ParamKind| matches!(p, ParamKind::Scalar { ty, .. } if *ty == t);
    if sig.params.len() != 2
        || !sig.params.iter().all(scalar_t)
        || sig.result != Some(Ty::Scalar(t))
    {
        return Err(refuse(
            "a combine function that is not (a: T, b: T) -> T over the collective's value type",
        ));
    }
    if sig.barrier {
        return Err(refuse("a combine function that reaches a barrier"));
    }
    Ok(())
}

/// Check a `Stmt::CollectiveTuple` and declare its result locals (R5.7 D4b): the launch and scope rules of a
/// collective, a `ReduceWith` or `ScanWith` kind, numeric component values, and a combine function over the
/// component types.
pub(super) fn check_collective_tuple(
    k: &KernelFn,
    st: &Stmt,
    sc: &mut Scope,
    declared_here: &mut Vec<usize>,
) -> Result<(), KernelError> {
    let Stmt::CollectiveTuple {
        kind,
        values,
        results,
        scope,
    } = st
    else {
        unreachable!("check_collective_tuple is called for a CollectiveTuple");
    };
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    if !matches!(scope, ExecScope::Subgroup | ExecScope::Block) {
        return Err(KernelError::BadBarrierScope);
    }
    let (CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine }) = kind
    else {
        return Err(refuse(
            "a tuple collective other than ReduceWith or ScanWith",
        ));
    };
    if values.is_empty() || values.len() != results.len() {
        return Err(refuse(
            "a tuple collective with no values, or not one result local per value",
        ));
    }
    let mut tys = Vec::with_capacity(values.len());
    for v in values {
        let Ty::Scalar(t) = check_expr(k, v, sc)? else {
            return Err(refuse("a packed collective value"));
        };
        if !value_type(t) {
            return Err(refuse(VALUE_TYPES));
        }
        tys.push(t);
    }
    check_tuple_combine(sc, *combine, &tys)?;
    for (local, t) in results.iter().zip(&tys) {
        declare(k, *local, Ty::Scalar(*t), sc, declared_here)?;
    }
    Ok(())
}

/// The function a tuple collective names is a plain function `(a0.., b0..) -> (r0..)` over the component types `tys`.
fn check_tuple_combine(sc: &Scope, callee: u32, tys: &[ElementKind]) -> Result<(), KernelError> {
    if sc.callees.is_empty() {
        return Err(KernelError::CallUnsupported {
            what: "a combining collective outside a module (check_module resolves its function)",
        });
    }
    let Some(sig) = sc.callees.get(callee as usize) else {
        return Err(KernelError::BadCallee { callee });
    };
    let scalar_of =
        |p: &ParamKind, t: ElementKind| matches!(p, ParamKind::Scalar { ty, .. } if *ty == t);
    let params_ok = sig.params.len() == 2 * tys.len()
        && tys.iter().enumerate().all(|(i, t)| {
            scalar_of(&sig.params[i], *t) && scalar_of(&sig.params[tys.len() + i], *t)
        });
    let want: Vec<Ty> = tys.iter().map(|t| Ty::Scalar(*t)).collect();
    let got: Vec<Ty> = sig.result.iter().chain(&sig.extra).copied().collect();
    if !params_ok || got != want {
        return Err(refuse(
            "a combine function that is not (a0.., b0..) -> (r0..) over the collective's component types",
        ));
    }
    if sig.barrier {
        return Err(refuse("a combine function that reaches a barrier"));
    }
    Ok(())
}

pub(super) const VALUE_TYPES: &str = "a collective value outside integers, F16, Bf16, F32 and F64";

pub(super) fn value_type(t: ElementKind) -> bool {
    use ElementKind::{Bf16, F16, F32, F64};
    types::int_range(t).is_some() || matches!(t, F16 | Bf16 | F32 | F64)
}

fn refuse(what: &'static str) -> KernelError {
    KernelError::CollectiveUnsupported { what }
}

/// A lane index, distance or mask is an integer.
pub(super) fn lane_operand(k: &KernelFn, e: &ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, e, sc)? {
        Ty::Scalar(t) if types::int_range(t).is_some() => Ok(()),
        _ => Err(KernelError::TypeMismatch {
            what: "a collective's lane operand",
        }),
    }
}

/// The fold of a reduction or scan over values of type `t`.
pub(super) fn fold_op(op: ReduceOp, t: ElementKind) -> Result<(), KernelError> {
    let int = types::int_range(t).is_some();
    let ok = match op {
        ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min | ReduceOp::Prod => true,
        ReduceOp::And | ReduceOp::Or | ReduceOp::Xor => int,
        _ => false,
    };
    if !ok {
        return Err(refuse(
            "a collective fold outside Sum, Max, Min, Prod and the integer bit ops",
        ));
    }
    Ok(())
}
