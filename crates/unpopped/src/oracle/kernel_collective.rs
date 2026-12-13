// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a collective computes** (ROADMAP U5 P5, `docs/options-u5-collectives-and-richer-reductions.md`): the
//! per-lane results of one rendezvous. The driver (`kernel_launch`) stops every thread of the scope at the
//! statement, each having contributed its value, and calls [`results`] once all have arrived.
//!
//! The rules, for `n` lanes in ascending order (a lane's index is its position in the scope):
//!
//! - **Shuffle** `Idx`/`Broadcast`: lane `i` gets the value of lane `operand mod n`. `Up`: lane `i - operand` if it
//!   exists, else its own value. `Down`: lane `i + operand` if it exists, else its own. `Xor`: lane `i ^ operand` if
//!   it exists, else its own. (CUDA's out-of-range rule: a lane with no source keeps its value.)
//! - **Vote** `All`/`Any`/`Uniform`: `1` or `0` (a `U32`) for "every / some lane's value is non-zero" / "all lanes agree on
//!   whether it is" (a NaN is non-zero).
//!   `Ballot`: a `U32` whose bit `i` is lane `i`'s predicate; more than 32 lanes is a typed trap.
//! - **Reduce** `op`: every lane gets the left fold of the values in lane order. **Scan**: lane `i` gets the fold of
//!   lanes `0..=i` (`0..i` when exclusive; lane 0 then gets the identity of `Sum`/`And`/`Or`/`Xor`, and for `Max`/`Min`/`Prod` the fold's identity: `-inf`/`+inf`/1 on a float, the type's minimum/maximum/1 on an integer: U53). Float `Sum` is
//!   the left fold in lane order, which a device may reassociate (compare within a tolerance, not bytes).
//!
//! A collective does **not** order memory: it is a rendezvous that exchanges registers, not a fence, so accesses on
//! either side of it still race unless a barrier orders them.

use super::kernel_eval::{KernelTrap, Machine, wrap};
use super::plan_eval::sort_key_cmp;
use super::{Val, int_val};
use crate::ir::ReduceOp;
use crate::ir::{ScalarExpr, SortOrder};
use crate::kernel::{CollectiveKind, ShuffleMode, VoteKind};
use crate::types;
use crate::types::Ty;
use unpopped_vocab::ElementKind;

/// A collective with its expressions evaluated away: what the driver needs once every lane has arrived.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Plan {
    Shuffle(ShuffleMode),
    Vote(VoteKind),
    MatchAny,
    Reduce(ReduceOp),
    Scan(ReduceOp, bool),
    Broadcast,
    TransposeM8N8,
    /// A stable comparison sort of the values.
    Sort(SortOrder),
    /// The left fold under the module function with this index.
    ReduceWith(u32),
    /// The inclusive prefix fold under the module function with this index.
    ScanWith(u32),
}

/// Applies the module function `f` to `(a, b)`: the oracle's way into a user combine.
pub(super) type Apply<'a> = dyn FnMut(u32, Val, Val) -> Result<Val, KernelTrap> + 'a;

/// One lane's contribution: its value, the operand of a shuffle or broadcast, and where the result goes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Contribution {
    pub(super) plan: Plan,
    /// The type of `value`.
    pub(super) ty: ElementKind,
    pub(super) value: Val,
    pub(super) operand: i128,
    /// The local that receives the lane's result.
    pub(super) result: u32,
}

/// Every lane's result, in lane order.
pub(super) fn results(
    lanes: &[Contribution],
    apply: &mut Apply<'_>,
) -> Result<Vec<Val>, KernelTrap> {
    let n = lanes.len() as i128;
    let (plan, ty) = (lanes[0].plan, lanes[0].ty);
    Ok(match plan {
        Plan::Shuffle(mode) => (0..n)
            .map(|i| lanes[source(mode, i, lanes[i as usize].operand, n) as usize].value)
            .collect(),
        Plan::Broadcast => (0..n)
            .map(|i| lanes[lanes[i as usize].operand.rem_euclid(n) as usize].value)
            .collect(),
        Plan::Vote(kind) => vote(kind, lanes)?,
        Plan::MatchAny => match_any(lanes)?,
        Plan::TransposeM8N8 => transpose_m8n8(lanes)?,
        Plan::Sort(order) => sorted(order, ty, lanes),
        Plan::Reduce(op) => {
            let all = fold(op, ty, lanes.iter().map(|l| l.value))?;
            vec![all; lanes.len()]
        }
        Plan::Scan(op, exclusive) => scan(op, ty, exclusive, lanes)?,
        Plan::ReduceWith(f) => {
            let mut acc = lanes[0].value;
            for l in &lanes[1..] {
                acc = apply(f, acc, l.value)?;
            }
            vec![acc; lanes.len()]
        }
        Plan::ScanWith(f) => {
            let mut acc = lanes[0].value;
            let mut out = vec![acc];
            for l in &lanes[1..] {
                acc = apply(f, acc, l.value)?;
                out.push(acc);
            }
            out
        }
    })
}

/// The lane a shuffle of `mode` reads for lane `i` (itself when there is no such lane).
fn source(mode: ShuffleMode, i: i128, operand: i128, n: i128) -> i128 {
    let want = match mode {
        ShuffleMode::Idx => return operand.rem_euclid(n),
        ShuffleMode::Up => i - operand,
        ShuffleMode::Down => i + operand,
        _ => i ^ operand,
    };
    if (0..n).contains(&want) { want } else { i }
}

fn truthy(v: Val, ty: ElementKind) -> bool {
    if types::int_range(ty).is_some() {
        v.i128() != 0
    } else {
        v.f64() != 0.0
    }
}

/// [`CollectiveKind::Sort`]: the lanes' values in `order`; `sort_by` is stable, so equal keys keep lane order.
fn sorted(order: SortOrder, ty: ElementKind, lanes: &[Contribution]) -> Vec<Val> {
    let mut out: Vec<Val> = lanes.iter().map(|l| l.value).collect();
    let integer = types::int_range(ty).is_some();
    out.sort_by(|a, b| {
        let c = if integer {
            a.i128().cmp(&b.i128())
        } else {
            sort_key_cmp(a.f64(), b.f64())
        };
        match order {
            SortOrder::Asc => c,
            SortOrder::Desc => c.reverse(),
        }
    });
    out
}

/// [`CollectiveKind::TransposeM8N8`]: element `(row, col)` starts in lane `4 * row + col / 2`, half `col % 2`.
fn transpose_m8n8(lanes: &[Contribution]) -> Result<Vec<Val>, KernelTrap> {
    if lanes.len() != 32 {
        return Err(KernelTrap::Unsupported(
            "TransposeM8N8 over a subgroup that is not 32 lanes",
        ));
    }
    let element = |row: usize, col: usize| {
        (lanes[4 * row + col / 2].value.i128() >> (16 * (col % 2))) & 0xFFFF
    };
    Ok((0..32)
        .map(|l| {
            let (col, row) = (l / 4, 2 * (l % 4));
            int_val(
                element(row, col) | element(row + 1, col) << 16,
                ElementKind::U32,
            )
        })
        .collect())
}

/// Lane `i` gets the mask of the lanes whose value has the same bits as lane `i`'s (`match.any.sync`).
fn match_any(lanes: &[Contribution]) -> Result<Vec<Val>, KernelTrap> {
    if lanes.len() > 32 {
        return Err(KernelTrap::Unsupported("a match over more than 32 lanes"));
    }
    let bits = |l: &Contribution| -> i128 {
        if types::int_range(l.ty).is_some() {
            l.value.i128()
        } else {
            i128::from(l.value.f64().to_bits())
        }
    };
    Ok(lanes
        .iter()
        .map(|me| {
            let mask = lanes
                .iter()
                .enumerate()
                .filter(|(_, o)| bits(o) == bits(me))
                .fold(0, |m, (j, _)| m | (1_i128 << j));
            int_val(mask, ElementKind::U32)
        })
        .collect())
}

fn vote(kind: VoteKind, lanes: &[Contribution]) -> Result<Vec<Val>, KernelTrap> {
    let flags: Vec<bool> = lanes.iter().map(|l| truthy(l.value, l.ty)).collect();
    let u32v = |v: i128| int_val(v, ElementKind::U32);
    let one = match kind {
        VoteKind::All => u32v(i128::from(flags.iter().all(|f| *f))),
        VoteKind::Any => u32v(i128::from(flags.iter().any(|f| *f))),
        VoteKind::Uniform => u32v(i128::from(flags.iter().all(|f| *f == flags[0]))),
        _ => {
            if flags.len() > 32 {
                return Err(KernelTrap::Unsupported("a ballot over more than 32 lanes"));
            }
            u32v(
                flags
                    .iter()
                    .enumerate()
                    .fold(0, |m, (i, f)| m | (i128::from(*f) << i)),
            )
        }
    };
    Ok(vec![one; lanes.len()])
}

fn scan(
    op: ReduceOp,
    ty: ElementKind,
    exclusive: bool,
    lanes: &[Contribution],
) -> Result<Vec<Val>, KernelTrap> {
    let mut out = Vec::with_capacity(lanes.len());
    let mut acc: Option<Val> = None;
    for l in lanes {
        let before = acc;
        acc = Some(match acc {
            None => l.value,
            Some(a) => combine(op, ty, a, l.value)?,
        });
        out.push(if exclusive {
            before.map_or_else(|| identity(op, ty), Ok)?
        } else {
            acc.expect("just set")
        });
    }
    Ok(out)
}

fn fold(op: ReduceOp, ty: ElementKind, vals: impl Iterator<Item = Val>) -> Result<Val, KernelTrap> {
    let mut vals = vals;
    let first = vals.next().expect("a scope has at least one lane");
    vals.try_fold(first, |a, b| combine(op, ty, a, b))
}

/// What an exclusive scan hands lane 0: the identity of the fold. `Sum`, `Or` and `Xor` 0, `And` all ones, and (U53) `Max`
/// the least value (`-inf` on a float, the type's minimum on an integer), `Min` the greatest (`+inf`, the type's maximum)
/// and `Prod` 1. Reading of the PM ruling Q12 "follow the exclusive `Mean` precedent": follow its *shape* (an exclusive
/// scan of these folds is admitted, lane 0 is a stated value), not its NaN, which is `Mean`'s `0 / 0` and has no
/// counterpart for these monoids.
fn identity(op: ReduceOp, ty: ElementKind) -> Result<Val, KernelTrap> {
    let int = types::int_range(ty);
    if let ReduceOp::Max | ReduceOp::Min | ReduceOp::Prod = op {
        return Ok(match int {
            None => Val::Float(match op {
                ReduceOp::Max => f64::NEG_INFINITY,
                ReduceOp::Min => f64::INFINITY,
                _ => 1.0,
            }),
            Some((lo, hi)) => int_val(
                match op {
                    ReduceOp::Max => lo,
                    ReduceOp::Min => hi,
                    _ => 1,
                },
                ty,
            ),
        });
    }
    let int = int.is_some();
    Ok(match (op, int) {
        (ReduceOp::Sum | ReduceOp::Or | ReduceOp::Xor, true) => int_val(0, ty),
        (ReduceOp::Sum, false) => Val::Float(0.0),
        (ReduceOp::And, true) => int_val(wrap(ty, -1), ty),
        _ => {
            return Err(KernelTrap::Unsupported(
                "an exclusive scan with no identity",
            ));
        }
    })
}

/// `a op b` at type `ty`: an integer wraps; a float rounds once to `ty`; `Max`/`Min` keep the first of equal values
/// and propagate NaN, as the reductions do.
fn combine(op: ReduceOp, ty: ElementKind, a: Val, b: Val) -> Result<Val, KernelTrap> {
    if types::int_range(ty).is_some() {
        let (x, y) = (a.i128(), b.i128());
        let r = match op {
            ReduceOp::Sum => wrap(ty, x + y),
            ReduceOp::Max => x.max(y),
            ReduceOp::Min => x.min(y),
            // the product of two 64-bit values can exceed i128; the low bits are all `wrap` keeps
            ReduceOp::Prod => wrap(ty, x.wrapping_mul(y)),
            ReduceOp::And => x & y,
            ReduceOp::Or => x | y,
            ReduceOp::Xor => x ^ y,
            _ => {
                return Err(KernelTrap::Unsupported(
                    "a collective combine outside the v1 set",
                ));
            }
        };
        return Ok(int_val(r, ty));
    }
    let (x, y) = (a.f64(), b.f64());
    let r = match op {
        ReduceOp::Sum => x + y,
        ReduceOp::Max => nan_first(x, y, y > x),
        ReduceOp::Min => nan_first(x, y, y < x),
        ReduceOp::Prod => x * y,
        _ => {
            return Err(KernelTrap::Unsupported(
                "a collective combine outside the v1 set",
            ));
        }
    };
    Ok(Val::Float(super::value::round_to_compute(r, ty)))
}

/// `Max`/`Min` on floats: a NaN is kept once seen; otherwise the strictly better one replaces.
fn nan_first(x: f64, y: f64, y_better: bool) -> f64 {
    if x.is_nan() {
        x
    } else if y.is_nan() || y_better {
        y
    } else {
        x
    }
}

/// One lane's contribution to a tuple collective (R5.7 D4b): its component values, the combine function, whether the
/// result is a scan, and the locals that receive the lane's state.
#[derive(Clone, Debug)]
pub(super) struct TupleContribution {
    pub(super) combine: u32,
    pub(super) scan: bool,
    pub(super) values: Vec<Val>,
    pub(super) results: Vec<u32>,
}

/// Applies the module function `f` to the states `(a, b)`: the oracle's way into a tuple combine.
pub(super) type ApplyTuple<'a> =
    dyn FnMut(u32, &[Val], &[Val]) -> Result<Vec<Val>, KernelTrap> + 'a;

/// Every lane's state after a tuple collective, in lane order: the left fold of the lanes' states under the combine
/// (every lane gets the last state for a reduce, lane `i` the fold of `0..=i` for a scan).
pub(super) fn tuple_results(
    lanes: &[TupleContribution],
    apply: &mut ApplyTuple<'_>,
) -> Result<Vec<Vec<Val>>, KernelTrap> {
    let f = lanes[0].combine;
    let mut acc = lanes[0].values.clone();
    let mut prefixes = vec![acc.clone()];
    for l in &lanes[1..] {
        acc = apply(f, &acc, &l.values)?;
        prefixes.push(acc.clone());
    }
    Ok(if lanes[0].scan {
        prefixes
    } else {
        vec![acc; lanes.len()]
    })
}

impl Machine<'_> {
    /// This thread's contribution to a `Stmt::CollectiveTuple`: its component values evaluated.
    pub(super) fn tuple_contribution(
        &self,
        st: &crate::kernel::Stmt,
    ) -> Result<TupleContribution, KernelTrap> {
        let crate::kernel::Stmt::CollectiveTuple {
            kind,
            values,
            results,
            ..
        } = st
        else {
            unreachable!("tuple_contribution is called for a CollectiveTuple");
        };
        let (combine, scan) = match kind {
            CollectiveKind::ReduceWith { combine } => (*combine, false),
            CollectiveKind::ScanWith { combine } => (*combine, true),
            _ => {
                return Err(KernelTrap::Unsupported(
                    "a tuple collective other than ReduceWith or ScanWith",
                ));
            }
        };
        Ok(TupleContribution {
            combine,
            scan,
            values: values
                .iter()
                .map(|v| self.eval_expr(v))
                .collect::<Result<_, _>>()?,
            results: results.clone(),
        })
    }
}

impl Machine<'_> {
    /// This thread's contribution to the collective `kind`: `value` and the operand evaluated, the type of `value`
    /// resolved. (The checker has already typed everything, so an odd type is a bug and a typed trap.)
    pub(super) fn contribution(
        &self,
        kind: &CollectiveKind,
        value: &ScalarExpr,
        result: u32,
    ) -> Result<Contribution, KernelTrap> {
        let Ty::Scalar(ty) = types::infer_ty_in(value, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("ill-typed collective value"))?
        else {
            return Err(KernelTrap::Unsupported("a packed collective value"));
        };
        let (plan, operand) = match kind {
            CollectiveKind::Shuffle { mode, operand } => {
                (Plan::Shuffle(*mode), self.eval_expr(operand)?.i128())
            }
            CollectiveKind::Broadcast { lane } => (Plan::Broadcast, self.eval_expr(lane)?.i128()),
            CollectiveKind::Vote(VoteKind::BallotWord(_)) => {
                return Err(KernelTrap::Unsupported(
                    "VoteKind::BallotWord is lowered only by an NVIDIA emitter",
                ));
            }
            CollectiveKind::MatchAll => {
                return Err(KernelTrap::Unsupported(
                    "CollectiveKind::MatchAll is lowered only by an NVIDIA emitter",
                ));
            }
            CollectiveKind::Vote(v) => (Plan::Vote(*v), 0),
            CollectiveKind::MatchAny => (Plan::MatchAny, 0),
            CollectiveKind::TransposeM8N8 => (Plan::TransposeM8N8, 0),
            CollectiveKind::Sort { order } => (Plan::Sort(*order), 0),
            CollectiveKind::Reduce(op) => (Plan::Reduce(*op), 0),
            CollectiveKind::Scan { op, exclusive } => (Plan::Scan(*op, *exclusive), 0),
            CollectiveKind::ReduceWith { combine } => (Plan::ReduceWith(*combine), 0),
            CollectiveKind::ScanWith { combine } => (Plan::ScanWith(*combine), 0),
        };
        // a vote's value is a predicate: tested as an `If` tests it, then contributed as `0` or `1`
        let (ty, value) = if matches!(plan, Plan::Vote(_)) {
            let flag = i128::from(self.value_taken(value)?);
            (ElementKind::U32, int_val(flag, ElementKind::U32))
        } else {
            (ty, self.eval_expr(value)?)
        };
        Ok(Contribution {
            plan,
            ty,
            value,
            operand,
            result,
        })
    }
}
