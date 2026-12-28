// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forward mode of the collectives that fold with a user combine function, `ReduceWith` and `ScanWith`. The tangent is the
//! same left fold in lane order, run through the combine function's derivative: a loop over the lanes broadcasts each
//! lane's value and tangent, and calls the derivative on what has been folded so far.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, CallArg, CollectiveKind, Stmt, Unroll};
use unpopped_vocab::ElementKind;

use crate::calls::{Body, Wanted};
use crate::folds::{Emit, binary, index, select};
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
        let (Scope::Block, Some(launch)) = (scope, &body.source.launch) else {
            return Err(AutodiffError::Unsupported(format!(
                "a combining collective over {scope:?} scope or in a function with no launch"
            )));
        };
        let lanes = index(launch.block.iter().map(|&n| i128::from(n)).product());
        let derivative = match body.variants.custom_forward(function) {
            Some(custom) => custom,
            None => body
                .variants
                .index(Wanted::Derivative(function, vec![0, 1])),
        };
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
        let first = CollectiveKind::Broadcast { lane: index(0) };
        let acc = e.collective(elem, first.clone(), x.clone());
        let dacc = e.collective(elem, first, dx.clone());
        let (ScalarExpr::Local(acc_local), ScalarExpr::Local(dacc_local)) = (&acc, &dacc) else {
            unreachable!("a collective result is a local");
        };
        let j = e.fresh(ElementKind::U32);
        let mut inner = Vec::new();
        {
            let mut e = Emit {
                locals: &mut *e.locals,
                out: &mut inner,
                scope,
            };
            let lane = ScalarExpr::Local(j);
            let broadcast = CollectiveKind::Broadcast { lane: lane.clone() };
            let xj = e.collective(elem, broadcast.clone(), x);
            let dxj = e.collective(elem, broadcast, dx);
            let (next, dnext) = (e.fresh(elem), e.fresh(elem));
            e.out.push(Stmt::CallTuple {
                callee: derivative,
                args: [&acc, &xj, &dacc, &dxj]
                    .map(|a| CallArg::Scalar(a.clone()))
                    .to_vec(),
                results: vec![next, dnext],
            });
            for (kept, new) in [(*acc_local, next), (*dacc_local, dnext)] {
                let new = ScalarExpr::Local(new);
                let value = match &rank {
                    None => new,
                    Some(rank) => select(
                        binary(BinaryOp::CmpLe, &lane, rank),
                        &new,
                        &ScalarExpr::Local(kept),
                    ),
                };
                e.out.push(Stmt::Assign { local: kept, value });
            }
        }
        e.out.push(Stmt::For {
            local: j,
            start: index(1),
            end: lanes,
            step: index(1),
            unroll: Unroll::default(),
            body: Block(inner),
        });
        e.out.push(Stmt::Let {
            local: d,
            init: dacc.clone(),
        });
        Ok(())
    }
}
