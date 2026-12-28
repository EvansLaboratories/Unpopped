// SPDX-License-Identifier: MIT OR Apache-2.0
//! Forward mode of the collectives whose tangent is not the same collective over the tangents: the product folds, the
//! maximum and minimum scans and the sort. Each runs further collectives after the original one, over the same scope.

use unpopped::exec::Scope;
use unpopped::ir::{BinaryOp, ReduceOp, ScalarExpr, SortOrder};
use unpopped::kernel::{Block, CollectiveKind, KernelFn, LocalDecl, ShuffleMode, Stmt, Unroll};
use unpopped_vocab::ElementKind;

use crate::calls::Body;
use crate::{AutodiffError, Tangents};

/// The collectives that compute one tangent: the locals they declare, and the statements in order.
pub(crate) struct Emit<'a> {
    pub(crate) locals: &'a mut Vec<LocalDecl>,
    pub(crate) out: &'a mut Vec<Stmt>,
    pub(crate) scope: Scope,
}

impl Emit<'_> {
    pub(crate) fn fresh(&mut self, elem: ElementKind) -> u32 {
        self.locals.push(LocalDecl::scalar(elem));
        (self.locals.len() - 1) as u32
    }

    /// A new local of type `elem` holding `init`, as an expression.
    pub(crate) fn let_(&mut self, elem: ElementKind, init: ScalarExpr) -> ScalarExpr {
        let local = self.fresh(elem);
        self.out.push(Stmt::Let { local, init });
        ScalarExpr::Local(local)
    }

    /// A new local of type `elem` holding what the lane receives from `kind` over `value`, as an expression.
    pub(crate) fn collective(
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

    /// This lane's index in the scope.
    pub(crate) fn rank(&mut self) -> ScalarExpr {
        let ones = self.let_(ElementKind::U32, index(1));
        let kind = CollectiveKind::Scan {
            op: ReduceOp::Sum,
            exclusive: true,
        };
        self.collective(ElementKind::U32, kind, ones)
    }

    pub(crate) fn sum(&mut self, elem: ElementKind, value: ScalarExpr) -> ScalarExpr {
        self.collective(elem, CollectiveKind::Reduce(ReduceOp::Sum), value)
    }
}

pub(crate) fn binary(op: BinaryOp, a: &ScalarExpr, b: &ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a.clone()), Box::new(b.clone()))
}

pub(crate) fn select(c: ScalarExpr, a: &ScalarExpr, b: &ScalarExpr) -> ScalarExpr {
    ScalarExpr::Select(Box::new(c), Box::new(a.clone()), Box::new(b.clone()))
}

pub(crate) fn index(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

/// The local a collective gave its result, the local its tangent goes in, and its scope.
#[derive(Clone, Copy)]
pub(crate) struct Target {
    pub(crate) result: u32,
    pub(crate) d: u32,
    pub(crate) scope: Scope,
}

impl Tangents {
    /// A collective and its tangent. The linear ones are the same collective over the tangents, emitted before it; the
    /// others are computed after it.
    pub(crate) fn collective_statement(
        &self,
        s: &Stmt,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Stmt::Collective {
            kind,
            value,
            result,
            scope,
        } = s
        else {
            return Err(AutodiffError::Unsupported("this collective".into()));
        };
        match kind {
            CollectiveKind::Reduce(ReduceOp::Sum)
            | CollectiveKind::Scan {
                op: ReduceOp::Sum, ..
            }
            | CollectiveKind::Broadcast { .. }
            | CollectiveKind::Shuffle { .. } => {
                self.linear_collective(s, out)?;
                out.push(s.clone());
                Ok(())
            }
            CollectiveKind::ReduceWith { .. } | CollectiveKind::ScanWith { .. } => {
                self.user_combine(s, body, out)
            }
            _ => {
                out.push(s.clone());
                // an integer result (a vote, a match, an integer fold or sort) has no tangent
                if self.local(*result).is_none() {
                    return Ok(());
                }
                self.other_collective(kind, value, (*result, *scope), body, out)
            }
        }
    }

    /// The tangent of the collective `kind`, after it, for the folds and the sort that need more than the same collective
    /// over the tangents; any other collective is refused by name.
    pub(crate) fn other_collective(
        &self,
        kind: &CollectiveKind,
        value: &ScalarExpr,
        (result, scope): (u32, Scope),
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(d) = self.local(result) else {
            return Ok(());
        };
        let at = Target { result, d, scope };
        match kind {
            CollectiveKind::Reduce(ReduceOp::Prod) => self.product(None, value, at, body, out),
            CollectiveKind::Scan {
                op: ReduceOp::Prod,
                exclusive,
            } => self.product(Some(*exclusive), value, at, body, out),
            CollectiveKind::Reduce(op @ (ReduceOp::Max | ReduceOp::Min)) => {
                self.extreme_collective(*op, value, (result, scope), body, out)
            }
            CollectiveKind::Scan {
                op: op @ (ReduceOp::Max | ReduceOp::Min),
                exclusive,
            } => self.extreme_scan((*op, *exclusive), value, at, body, out),
            CollectiveKind::Sort { order } => self.sort(*order, value, at, body, out),
            _ => Err(AutodiffError::Unsupported(format!(
                "the collective {kind:?}"
            ))),
        }
    }

    /// The tangent `d` of a product of `value`, a reduction (`scan` is `None`) or a scan (exclusive or not): the sum over
    /// the lanes folded of that lane's tangent times the product of the other lanes. It is written so that no lane divides by zero: with no zero lane it is the product times the sum of
    /// `dx / x`; with one, the product of the others times that lane's tangent; with more, zero. A lane so small that
    /// `dx / x` overflows, or an infinite lane, can give an infinite or NaN tangent where the exact one is finite.
    fn product(
        &self,
        scan: Option<bool>,
        value: &ScalarExpr,
        at: Target,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let elem = body.locals[at.result as usize].elem;
        let mut e = Emit {
            locals: &mut body.locals,
            out,
            scope: at.scope,
        };
        let (zero, one) = (self.constant(0.0, elem), self.constant(1.0, elem));
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(value)?);
        let [zeros, rest, ratios, at_zero] =
            product_folds(&mut e, scan, elem, &[x, dx, zero.clone(), one]);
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
            local: at.d,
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
        at: Target,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let elem = body.locals[at.result as usize].elem;
        let mut e = Emit {
            locals: &mut body.locals,
            out,
            scope: at.scope,
        };
        let zero = self.constant(0.0, elem);
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(value)?);
        let scan = |exclusive| CollectiveKind::Scan { op, exclusive };
        let with = e.collective(elem, scan(false), x.clone());
        let before = e.collective(elem, scan(true), x.clone());
        let rank = e.rank();
        let marker = record_marker(op, (&x, &with), (&before, rank));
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
            local: at.d,
            init: tangent,
        });
        Ok(())
    }

    /// The tangent `d` of a sort of `value` over a `Block`: that of the lane whose value the sort puts at this lane's index.
    /// A loop over the lanes broadcasts each lane's value and tangent, and a reduction counts the lanes that sort before
    /// it, by the sort's rule: `NaN` greatest, `-0.0` equal to `0.0`, equal keys in lane order. The loop's bound is the
    /// launch's block size: a count read from a collective differs between lanes for the checker.
    fn sort(
        &self,
        order: SortOrder,
        value: &ScalarExpr,
        at: Target,
        body: &mut Body<'_, '_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let (Scope::Block, Some(lanes)) = (at.scope, block_lanes(body.source)) else {
            return Err(AutodiffError::Unsupported(format!(
                "a sort over {:?} scope or in a function with no launch",
                at.scope
            )));
        };
        let elem = body.locals[at.result as usize].elem;
        let mut e = Emit {
            locals: &mut body.locals,
            out,
            scope: at.scope,
        };
        let x = e.let_(elem, value.clone());
        let dx = e.let_(elem, self.or_zero(value)?);
        let rank = e.rank();
        let keys = Keys { x, dx, rank };
        e.out.push(Stmt::Let {
            local: at.d,
            init: self.constant(0.0, elem),
        });
        let j = e.fresh(ElementKind::U32);
        let mut inner = Vec::new();
        {
            let mut e = Emit {
                locals: &mut *e.locals,
                out: &mut inner,
                scope: at.scope,
            };
            sort_step(&mut e, order, &keys, ScalarExpr::Local(j), (at.d, elem));
        }
        e.out.push(over_lanes(j, 0, lanes, inner));
        Ok(())
    }
}

/// A lane's index plus one when it is a record (its value `x` is the extreme `with` up to and including it, and the lanes
/// `before` it are strictly worse or there are none), else zero.
fn record_marker(
    op: ReduceOp,
    (x, with): (&ScalarExpr, &ScalarExpr),
    (before, rank): (&ScalarExpr, ScalarExpr),
) -> ScalarExpr {
    let worse = if op == ReduceOp::Max {
        BinaryOp::CmpLt
    } else {
        BinaryOp::CmpGt
    };
    let first_lane = binary(BinaryOp::CmpEq, &rank, &index(0));
    let improves = select(
        first_lane,
        &index(1),
        &select(binary(worse, before, with), &index(1), &index(0)),
    );
    let next = ScalarExpr::Add(Box::new(rank), Box::new(index(1)));
    select(
        binary(BinaryOp::CmpEq, x, with),
        &select(
            binary(BinaryOp::CmpEq, &improves, &index(1)),
            &next,
            &index(0),
        ),
        &index(0),
    )
}

/// The folds a product's tangent is built from, over the reduction's or the scan's lanes: the number of zero lanes, the
/// product of the others, the sum of their `dx / x`, and the sum of the zero lanes' tangents.
fn product_folds(
    e: &mut Emit<'_>,
    scan: Option<bool>,
    elem: ElementKind,
    operands: &[ScalarExpr; 4],
) -> [ScalarExpr; 4] {
    let [x, dx, zero, one] = operands;
    let fold = |op| match scan {
        None => CollectiveKind::Reduce(op),
        Some(exclusive) => CollectiveKind::Scan { op, exclusive },
    };
    let is_zero = binary(BinaryOp::CmpEq, x, zero);
    let zeros = e.let_(
        ElementKind::U32,
        select(is_zero.clone(), &index(1), &index(0)),
    );
    let zeros = e.collective(ElementKind::U32, fold(ReduceOp::Sum), zeros);
    let factor = e.let_(elem, select(is_zero.clone(), one, x));
    let rest = e.collective(elem, fold(ReduceOp::Prod), factor.clone());
    let ratio = ScalarExpr::Div(Box::new(dx.clone()), Box::new(factor));
    let ratio = e.let_(elem, ratio);
    let ratios = e.collective(elem, fold(ReduceOp::Sum), ratio);
    let at_zero = e.let_(elem, select(is_zero, dx, zero));
    let at_zero = e.collective(elem, fold(ReduceOp::Sum), at_zero);
    [zeros, rest, ratios, at_zero]
}

/// The number of threads of a block of `f`'s launch, which is the number of lanes of a `Block` collective.
pub(crate) fn block_lanes(f: &KernelFn) -> Option<ScalarExpr> {
    let launch = f.launch.as_ref()?;
    Some(index(launch.block.iter().map(|&n| i128::from(n)).product()))
}

/// A loop of counter `j` over the lanes from `start` to `lanes`.
pub(crate) fn over_lanes(j: u32, start: i128, lanes: ScalarExpr, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        local: j,
        start: index(start),
        end: lanes,
        step: index(1),
        unroll: Unroll::default(),
        body: Block(body),
    }
}

/// A sorting lane's key, its tangent and its index.
struct Keys {
    x: ScalarExpr,
    dx: ScalarExpr,
    rank: ScalarExpr,
}

/// One step of the sort's loop: count the lanes that sort before lane `lane`, and take that lane's tangent when the count
/// is this lane's index `rank`.
fn sort_step(
    e: &mut Emit<'_>,
    order: SortOrder,
    keys: &Keys,
    lane: ScalarExpr,
    (d, elem): (u32, ElementKind),
) {
    let Keys { x, dx, rank } = keys;
    let broadcast = |lane: &ScalarExpr| CollectiveKind::Broadcast { lane: lane.clone() };
    let xj = e.collective(elem, broadcast(&lane), x.clone());
    let dxj = e.collective(elem, broadcast(&lane), dx.clone());
    let precedes = sorts_before(order, (x, rank), (&xj, &lane));
    let precedes = e.let_(ElementKind::U32, precedes);
    let position = e.sum(ElementKind::U32, precedes);
    let mine = binary(BinaryOp::CmpEq, &position, rank);
    e.out.push(Stmt::Assign {
        local: d,
        value: select(mine, &dxj, &ScalarExpr::Local(d)),
    });
}

/// `1` when the key `a` of lane `i` sorts before the key `b` of lane `j` under `order`, else `0`.
fn sorts_before(
    order: SortOrder,
    (a, i): (&ScalarExpr, &ScalarExpr),
    (b, j): (&ScalarExpr, &ScalarExpr),
) -> ScalarExpr {
    let (first, second) = match order {
        SortOrder::Asc => (a, b),
        SortOrder::Desc => (b, a),
    };
    let flag = |c: ScalarExpr| select(c, &index(1), &index(0));
    let nan = |v: &ScalarExpr| flag(binary(BinaryOp::CmpNe, v, v));
    let by_lane = flag(binary(BinaryOp::CmpLt, i, j));
    let by_value = select(
        binary(BinaryOp::CmpLt, first, second),
        &index(1),
        &select(binary(BinaryOp::CmpGt, first, second), &index(0), &by_lane),
    );
    select(
        binary(BinaryOp::CmpEq, &nan(a), &nan(b)),
        &by_value,
        &flag(binary(BinaryOp::CmpLt, &nan(first), &nan(second))),
    )
}
