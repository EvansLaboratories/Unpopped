// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forward mode of the folds whose tangent is not the same fold of the tangents: the product reduction and the maximum and
//! minimum scans. Both run further collectives after the original one, over the same scope.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr};
use unpopped::kernel::{CollectiveKind, LocalDecl, ShuffleMode, Stmt};
use unpopped_vocab::ElementKind;

use crate::calls::Body;
use crate::{AutodiffError, Tangents};

/// The collectives that compute one tangent: the locals they declare, and the statements in order.
struct Emit<'a, 'b, 'c> {
    body: &'a mut Body<'b, 'c>,
    out: &'a mut Vec<Stmt>,
    scope: Scope,
}

impl Emit<'_, '_, '_> {
    fn fresh(&mut self, elem: ElementKind) -> u32 {
        self.body.locals.push(LocalDecl::scalar(elem));
        (self.body.locals.len() - 1) as u32
    }

    /// A new local of type `elem` holding `init`, as an expression.
    fn let_(&mut self, elem: ElementKind, init: ScalarExpr) -> ScalarExpr {
        let local = self.fresh(elem);
        self.out.push(Stmt::Let { local, init });
        ScalarExpr::Local(local)
    }

    /// A new local of type `elem` holding what the lane receives from `kind` over `value`, as an expression.
    fn collective(
        &mut self,
        elem: ElementKind,
        kind: CollectiveKind,
        value: ScalarExpr,
    ) -> ScalarExpr {
        let result = self.fresh(elem);
        self.out.push(Stmt::Collective {
            kind,
            value,
            result,
            scope: self.scope,
        });
        ScalarExpr::Local(result)
    }

    fn sum(&mut self, elem: ElementKind, value: ScalarExpr) -> ScalarExpr {
        self.collective(elem, CollectiveKind::Reduce(ReduceOp::Sum), value)
    }
}

fn binary(op: BinaryOp, a: &ScalarExpr, b: &ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()))
}

fn select(c: ScalarExpr, a: &ScalarExpr, b: &ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(c), Box::new(a.clone()), Box::new(b.clone()))
}

fn index(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

impl Tangents {
    /// The tangent `d` of a product reduction of `value`: the sum over lanes of that lane's tangent times the product of the
    /// other lanes. It is written so that no lane divides by zero: with no zero lane it is the product times the sum of
    /// `dx / x`; with one, the product of the others times that lane's tangent; with more, zero. A lane so small that
    /// `dx / x` overflows, or an infinite lane, can give an infinite or NaN tangent where the exact one is finite.
    pub(crate) fn product_collective(
        &self,
        value: &ScalarExpr,
        (result, d, scope): (u32, u32, Scope),
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let elem = body.locals[result as usize].elem;
        let mut e = Emit { body, out, scope };
        let (zero, one) = (self.constant(0.0, elem), self.constant(1.0, elem));
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(value)?);
        let is_zero = binary(BinaryOp::CmpEq, &x, &zero);
        let zeros = e.let_(
            ElementKind::U32,
            select(is_zero.clone(), &index(1), &index(0)),
        );
        let zeros = e.sum(ElementKind::U32, zeros);
        let factor = e.let_(elem, select(is_zero.clone(), &one, &x));
        let rest = e.collective(elem, CollectiveKind::Reduce(ReduceOp::Prod), factor.clone());
        let ratio = ScalarExpr::Div(Box::new(dx.clone()), Box::new(factor));
        let ratio = e.let_(elem, select(is_zero.clone(), &zero, &ratio));
        let ratios = e.sum(elem, ratio);
        let at_zero = e.let_(elem, select(is_zero, &dx, &zero));
        let at_zero = e.sum(elem, at_zero);
        let times = |a: &ScalarExpr, b: &ScalarExpr| {
            ScalarExpr::Mul(Box::new(a.clone()), Box::new(b.clone()))
        };
        let one_zero = select(
            binary(BinaryOp::CmpEq, &zeros, &index(1)),
            &times(&rest, &at_zero),
            &zero,
        );
        let tangent = select(
            binary(BinaryOp::CmpEq, &zeros, &index(0)),
            &times(&rest, &ratios),
            &one_zero,
        );
        e.out.push(Stmt::Let {
            local: d,
            init: tangent,
        });
        Ok(())
    }

    /// The tangent `d` of a maximum or minimum scan of `value`, by the reduction's rule: the first lane holding the extreme
    /// wins a tie. A lane is a record when its value is the extreme up to and including it and the lanes before it are
    /// strictly worse (or there are none). Each lane's tangent is that of the last record among the lanes the scan folds,
    /// fetched by its lane index; it is zero where there is none and where the extreme is NaN.
    pub(crate) fn extreme_scan(
        &self,
        (op, exclusive): (ReduceOp, bool),
        value: &ScalarExpr,
        (result, d, scope): (u32, u32, Scope),
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let elem = body.locals[result as usize].elem;
        let mut e = Emit { body, out, scope };
        let zero = self.constant(0.0, elem);
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(value)?);
        let scan = |exclusive| CollectiveKind::Scan { op, exclusive };
        let with = e.collective(elem, scan(false), x.clone());
        let before = e.collective(elem, scan(true), x.clone());
        let ones = e.let_(ElementKind::U32, index(1));
        let rank_scan = CollectiveKind::Scan {
            op: ReduceOp::Sum,
            exclusive: true,
        };
        let rank = e.collective(ElementKind::U32, rank_scan, ones);
        let worse = if op == ReduceOp::Max {
            BinaryOp::CmpLt
        } else {
            BinaryOp::CmpGt
        };
        let first_lane = binary(BinaryOp::CmpEq, &rank, &index(0));
        let improves = select(
            first_lane,
            &index(1),
            &select(binary(worse, &before, &with), &index(1), &index(0)),
        );
        let next = ScalarExpr::Add(Box::new(rank), Box::new(index(1)));
        let marker = select(
            binary(BinaryOp::CmpEq, &x, &with),
            &select(
                binary(BinaryOp::CmpEq, &improves, &index(1)),
                &next,
                &index(0),
            ),
            &index(0),
        );
        let marker = e.let_(ElementKind::U32, marker);
        let last = e.collective(
            ElementKind::U32,
            CollectiveKind::Scan {
                op: ReduceOp::Max,
                exclusive,
            },
            marker,
        );
        let none = binary(BinaryOp::CmpEq, &last, &index(0));
        let source = ScalarExpr::Sub(Box::new(last.clone()), Box::new(index(1)));
        let source = e.let_(ElementKind::U32, select(none.clone(), &index(0), &source));
        let shuffle = CollectiveKind::Shuffle {
            mode: ShuffleMode::Idx,
            operand: source,
        };
        let fetched = e.collective(elem, shuffle, dx);
        let received = if exclusive { before } else { with };
        let not_nan = binary(BinaryOp::CmpEq, &received, &received);
        let tangent = select(none, &zero, &select(not_nan, &fetched, &zero));
        e.out.push(Stmt::Let {
            local: d,
            init: tangent,
        });
        Ok(())
    }
}
