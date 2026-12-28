// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode of the collectives that move one lane's value to other lanes, `Broadcast` and `Shuffle`: each lane's
//! adjoint of its result goes back to the lane it was read from, which a test of the lane index finds.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, CollectiveKind, KernelFn, ShuffleMode, Stmt, Unroll};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

use crate::folds::{Emit, binary, index, select};
use crate::reverse::unsupported;
use crate::{AutodiffError, Tangents};

/// Admit a broadcast or shuffle whose lane operand is a `U32` that reads no local: the reverse sweep evaluates it again,
/// where a local may hold another value. A shuffle also needs a `Block` scope, whose lane count the launch states.
pub(crate) fn check(kind: &CollectiveKind, scope: Scope) -> Result<(), AutodiffError> {
    let operand = match kind {
        CollectiveKind::Broadcast { lane } => lane,
        CollectiveKind::Shuffle { operand, .. } if scope == Scope::Block => operand,
        _ => {
            return Err(unsupported(format!(
                "reverse mode of the collective {kind:?} over {scope:?} scope"
            )));
        }
    };
    // no locals are in scope for this typing, so an operand that reads one does not type
    if infer_ty_in(operand, ElementKind::F32, &[]).ok() != Some(Ty::Scalar(ElementKind::U32)) {
        return Err(unsupported(format!(
            "reverse mode of the collective {kind:?}, whose lane operand is not a U32 expression without locals"
        )));
    }
    Ok(())
}

/// The adjoint of a broadcast from `lane`: that lane receives the sum of every lane's adjoint, the others zero.
pub(crate) fn broadcast(
    lane: &ScalarExpr,
    (taken, elem, scope): (u32, ElementKind, Scope),
    rules: &Tangents,
    out: &mut KernelFn,
    body: &mut Vec<Stmt>,
) -> u32 {
    let mut e = Emit {
        locals: &mut out.locals,
        out: body,
        scope,
    };
    let rank = e.rank();
    let total = e.sum(elem, ScalarExpr::Local(taken));
    let zero = rules.constant(0.0, elem);
    let mine = select(binary(BinaryOp::CmpEq, &rank, lane), &total, &zero);
    let pulled = e.fresh(elem);
    e.out.push(Stmt::Let {
        local: pulled,
        init: mine,
    });
    pulled
}

/// The adjoint of a shuffle: a loop over the lanes broadcasts each lane's source and adjoint, and a lane adds the adjoints
/// of those that read from it.
pub(crate) fn shuffle(
    (mode, operand): (ShuffleMode, &ScalarExpr),
    (taken, elem, scope): (u32, ElementKind, Scope),
    rules: &Tangents,
    out: &mut KernelFn,
    body: &mut Vec<Stmt>,
) -> Result<u32, AutodiffError> {
    let Some(launch) = &out.launch else {
        return Err(unsupported(
            "reverse mode of a shuffle in a function with no launch",
        ));
    };
    let lanes = index(launch.block.iter().map(|&n| i128::from(n)).product());
    let zero = rules.constant(0.0, elem);
    let mut e = Emit {
        locals: &mut out.locals,
        out: body,
        scope,
    };
    let rank = e.rank();
    let Some(source) = source_lane(mode, &rank, operand, &lanes) else {
        return Err(unsupported(format!(
            "reverse mode of a shuffle of mode {mode:?}"
        )));
    };
    let source = e.let_(ElementKind::U32, source);
    let pulled = e.fresh(elem);
    e.out.push(Stmt::Let {
        local: pulled,
        init: zero,
    });
    let j = e.fresh(ElementKind::U32);
    let mut inner = Vec::new();
    {
        let mut e = Emit {
            locals: &mut *e.locals,
            out: &mut inner,
            scope,
        };
        let broadcast = CollectiveKind::Broadcast {
            lane: ScalarExpr::Local(j),
        };
        let from = e.collective(ElementKind::U32, broadcast.clone(), source);
        let adjoint = e.collective(elem, broadcast, ScalarExpr::Local(taken));
        let so_far = ScalarExpr::Local(pulled);
        let sum = ScalarExpr::Add(Box::new(so_far.clone()), Box::new(adjoint));
        e.out.push(Stmt::Assign {
            local: pulled,
            value: select(binary(BinaryOp::CmpEq, &from, &rank), &sum, &so_far),
        });
    }
    e.out.push(Stmt::For {
        local: j,
        start: index(0),
        end: lanes,
        step: index(1),
        unroll: Unroll::default(),
        body: Block(inner),
    });
    Ok(pulled)
}

/// The lane that lane `rank` of `lanes` reads under `mode`, by the rules of [`CollectiveKind::Shuffle`].
fn source_lane(
    mode: ShuffleMode,
    rank: &ScalarExpr,
    operand: &ScalarExpr,
    lanes: &ScalarExpr,
) -> Option<ScalarExpr> {
    let subtract =
        |a: &ScalarExpr, b: &ScalarExpr| ScalarExpr::Sub(Box::new(a.clone()), Box::new(b.clone()));
    Some(match mode {
        // an integer remainder is spelled from the total divide
        ShuffleMode::Idx => {
            let whole = ScalarExpr::Div(Box::new(operand.clone()), Box::new(lanes.clone()));
            let below = ScalarExpr::Mul(Box::new(whole), Box::new(lanes.clone()));
            subtract(operand, &below)
        }
        ShuffleMode::Up => select(
            binary(BinaryOp::CmpLe, operand, rank),
            &subtract(rank, operand),
            rank,
        ),
        ShuffleMode::Down => select(
            binary(BinaryOp::CmpLt, operand, &subtract(lanes, rank)),
            &ScalarExpr::Add(Box::new(rank.clone()), Box::new(operand.clone())),
            rank,
        ),
        ShuffleMode::Xor => {
            let other = binary(BinaryOp::BitXor, rank, operand);
            select(binary(BinaryOp::CmpLt, &other, lanes), &other, rank)
        }
        _ => return None,
    })
}
