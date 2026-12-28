// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forward mode of the collectives that fold with a user combine function, `ReduceWith` and `ScanWith`. The tangent is the
//! same left fold in lane order, run through the combine function's derivative: a loop over the lanes broadcasts each
//! lane's value and tangent, and calls the derivative on what has been folded so far.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{CallArg, CollectiveKind, Stmt};
use unpopped_vocab::ElementKind;

use crate::calls::{Body, Wanted};
use crate::folds::{Emit, binary, block_lanes, index, over_lanes, select};
use crate::{AutodiffError, Tangents};

impl Tangents {
    /// The collective `s` with its combine function copied into the produced module, then its tangent. Over a `Block`
    /// only: the loop's bound is the launch's block size.
    pub(crate) fn user_combine(
        &self,
        s: &Stmt,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let mut primal = s.clone();
        let Stmt::Collective {
            kind: CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine },
            value,
            result,
            scope,
        } = &mut primal
        else {
            return Err(AutodiffError::Unsupported("this collective".into()));
        };
        let (function, value, result, scope) = (*combine, value.clone(), *result, *scope);
        *combine = body.variants.index(Wanted::Copy(function));
        out.push(primal);
        let Some(d) = self.local(result) else {
            return Ok(());
        };
        let (Scope::Block, Some(lanes)) = (scope, block_lanes(body.source)) else {
            return Err(AutodiffError::Unsupported(format!(
                "a combining collective over {scope:?} scope or in a function with no launch"
            )));
        };
        let derivative = combine_derivative(body, function);
        let elem = body.locals[result as usize].elem;
        let inclusive_scan = matches!(
            s,
            Stmt::Collective {
                kind: CollectiveKind::ScanWith { .. },
                ..
            }
        );
        let mut e = Emit {
            locals: &mut body.locals,
            out,
            scope,
        };
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(&value)?);
        let rank = inclusive_scan.then(|| e.rank());
        let dacc = fold_lanes(&mut e, (derivative, elem), (x, dx), (lanes, rank));
        e.out.push(Stmt::Let {
            local: d,
            init: dacc,
        });
        Ok(())
    }
}

/// The function of the produced module that returns the value and tangent of the combine function `function`.
fn combine_derivative(body: &mut Body<'_, '_>, function: u32) -> u32 {
    match body.variants.custom_forward(function) {
        Some(custom) => custom,
        None => body
            .variants
            .index(Wanted::Derivative(function, vec![0, 1])),
    }
}

/// The fold of the lanes' values `x` and tangents `dx` in lane order through `derivative`, over every lane or, for a scan,
/// those up to `rank`; the folded tangent.
fn fold_lanes(
    e: &mut Emit<'_>,
    (derivative, elem): (u32, ElementKind),
    (x, dx): (ScalarExpr, ScalarExpr),
    (lanes, rank): (ScalarExpr, Option<ScalarExpr>),
) -> ScalarExpr {
    let first = CollectiveKind::Broadcast { lane: index(0) };
    let acc = e.collective(elem, first.clone(), x.clone());
    let dacc = e.collective(elem, first, dx.clone());
    let j = e.fresh(ElementKind::U32);
    let mut inner = Vec::new();
    let mut step = Emit {
        locals: &mut *e.locals,
        out: &mut inner,
        scope: e.scope,
    };
    let lane = ScalarExpr::Local(j);
    let broadcast = CollectiveKind::Broadcast { lane: lane.clone() };
    let xj = step.collective(elem, broadcast.clone(), x);
    let dxj = step.collective(elem, broadcast, dx);
    let folded = call_combine(&mut step, (derivative, elem), [&acc, &xj, &dacc, &dxj]);
    for (kept, new) in [&acc, &dacc].into_iter().zip(folded) {
        let value = match &rank {
            None => new,
            Some(rank) => select(binary(BinaryOp::CmpLe, &lane, rank), &new, kept),
        };
        let ScalarExpr::Local(local) = kept else {
            unreachable!("a collective result is a local");
        };
        step.out.push(Stmt::Assign {
            local: *local,
            value,
        });
    }
    e.out.push(over_lanes(j, 1, lanes, inner));
    dacc
}

/// Call the combine function's derivative on `(a, b, da, db)`; the value and tangent it returns.
fn call_combine(
    e: &mut Emit<'_>,
    (derivative, elem): (u32, ElementKind),
    args: [&ScalarExpr; 4],
) -> [ScalarExpr; 2] {
    let (next, dnext) = (e.fresh(elem), e.fresh(elem));
    e.out.push(Stmt::CallTuple {
        callee: derivative,
        args: args.map(|a| CallArg::Scalar(a.clone())).to_vec(),
        results: vec![next, dnext],
    });
    [ScalarExpr::Local(next), ScalarExpr::Local(dnext)]
}
