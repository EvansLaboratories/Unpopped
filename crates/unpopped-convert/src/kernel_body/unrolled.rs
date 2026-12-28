// SPDX-License-Identifier: MIT OR Apache-2.0
//! A loop whose trip count is a compile-time constant but is not the counted form `for (T i = a; i < b; i += s)` (ROADMAP U19
//! slice 5: the decode kernel's butterfly `for (uint32_t offset = BDX / 2; offset > 0; offset /= 2)`). The walker **runs the
//! loop over its induction variable** (start, condition and update all constant) and emits the body once per value, the
//! variable a constant local in each copy. At most `MAX_TRIPS` trips: a longer loop declines rather than bloating the IR.

use super::{Fixed, R, Sym, Walker, promote, text};
use std::collections::HashMap;
use tree_sitter::Node;
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind;

/// What a constant `for` loop steps through: where the counter starts, the bound and its type, and the update with its operand's type.
struct Trip {
    start: i128,
    bound: (i128, ElementKind),
    update: Update,
    operand_ty: ElementKind,
}

use super::globals::{fold, fold_with};
use unpopped::ir::ScalarExpr;

/// The most trips the walker unrolls.
const MAX_TRIPS: usize = 64;

/// How the induction variable moves each trip.
#[derive(Clone, Copy)]
enum Update {
    Add(i128),
    Mul(i128),
    Div(i128),
    Shl(i128),
    Shr(i128),
}

/// `x` wrapped into the range of integer type `t`; unchanged for any other type.
fn wrap_to(t: ElementKind, x: i128) -> i128 {
    match super::int_range(t) {
        Some((lo, hi)) => (x - lo).rem_euclid(hi - lo + 1) + lo,
        None => x,
    }
}

impl Update {
    fn is_shift(self) -> bool {
        matches!(self, Self::Shl(_) | Self::Shr(_))
    }

    /// The update with its operand converted to the type the operation is done in (a shift count keeps its own).
    fn converted(self, to: impl Fn(i128) -> i128) -> Self {
        match self {
            Self::Add(k) => Self::Add(to(k)),
            Self::Mul(k) => Self::Mul(to(k)),
            Self::Div(k) => Self::Div(to(k)),
            shift => shift,
        }
    }

    fn apply(self, v: i128) -> Option<i128> {
        match self {
            Self::Add(k) => v.checked_add(k),
            Self::Mul(k) => v.checked_mul(k),
            Self::Div(k) if k != 0 => Some(v / k),
            Self::Shl(k) if (0..64).contains(&k) => Some(v << k),
            Self::Shr(k) if (0..64).contains(&k) => Some(v >> k),
            _ => None,
        }
    }
}

impl<'s, 't> Walker<'s, 't> {
    /// A constant expression's value (its loads, if any, are dropped: a constant has none).
    pub(super) fn const_value(&mut self, n: Node<'_>) -> R<Option<i128>> {
        let mark = self.hoisted.len();
        let r = self.expr(n);
        self.hoisted.truncate(mark);
        Ok(fold(&r?.0))
    }

    /// [`fold`], also knowing the launch's block extents and the `const` locals recorded in `known`.
    pub(super) fn launch_fold(&self, e: &ScalarExpr) -> Option<i128> {
        let block = self.launch.as_ref().map(|l| l.block);
        fold_with(e, &|x| match x {
            ScalarExpr::Exec(unpopped::exec::ExecId::BlockDim(a)) => {
                block.map(|b| (i128::from(b[usize::from(*a).min(2)]), None))
            }
            ScalarExpr::Local(l) => self.known_local(*l),
            _ => None,
        })
    }

    /// A constant loop's expression value and type: [`Self::const_value`] with the launch folded in.
    fn loop_const_value(&mut self, n: Node<'_>) -> R<Option<(i128, ElementKind)>> {
        let mark = self.hoisted.len();
        let r = self.expr(n);
        self.hoisted.truncate(mark);
        let (e, t) = r?;
        Ok(self.launch_fold(&e).map(|v| (v, t)))
    }

    fn loop_update(&mut self, upd: Node<'_>, name: &str) -> R<Option<(Update, ElementKind)>> {
        let is_var = |n: Option<Node<'_>>| n.is_some_and(|a| text(a, self.src) == name);
        match upd.kind() {
            "update_expression" => {
                let op = upd
                    .child_by_field_name("operator")
                    .map(|o| text(o, self.src));
                if !is_var(upd.child_by_field_name("argument")) {
                    return Ok(None);
                }
                Ok(match op {
                    Some("++") => Some((Update::Add(1), ElementKind::I32)),
                    Some("--") => Some((Update::Add(-1), ElementKind::I32)),
                    _ => None,
                })
            }
            "assignment_expression" => {
                let (Some(l), Some(op), Some(r)) = (
                    upd.child_by_field_name("left"),
                    upd.child_by_field_name("operator"),
                    upd.child_by_field_name("right"),
                ) else {
                    return Ok(None);
                };
                if !is_var(Some(l)) {
                    return Ok(None);
                }
                let Some((k, kt)) = self.loop_const_value(r)? else {
                    return Ok(None);
                };
                Ok(match text(op, self.src) {
                    "+=" => Some(Update::Add(k)),
                    "-=" => Some(Update::Add(-k)),
                    "*=" => Some(Update::Mul(k)),
                    "/=" => Some(Update::Div(k)),
                    "<<=" => Some(Update::Shl(k)),
                    ">>=" => Some(Update::Shr(k)),
                    _ => None,
                }
                .map(|u| (u, kt)))
            }
            _ => Ok(None),
        }
    }

    /// `for (T v = C; v OP K; update) body` with every piece constant: the body once per value of `v`. `false` if the loop is
    /// not of that shape (nothing is emitted then).
    pub(super) fn constant_for(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<bool> {
        let (Some(init), Some(cond), Some(upd), Some(body)) = (
            n.child_by_field_name("initializer"),
            n.child_by_field_name("condition"),
            n.child_by_field_name("update"),
            n.child_by_field_name("body"),
        ) else {
            return Ok(false);
        };
        // an unrolled body has no loop of its own for a `break` or `continue`: it would leave the one around it
        // (in an inlined function with early returns a `return` is such a `break`)
        if super::loops_support::leaves_loop(body)
            || (self.flag_ret.is_some() && super::loops_support::has_return(body))
        {
            return Ok(false);
        }
        let Some((name, ty, a)) = self.for_init(init)? else {
            return Ok(false);
        };
        let Some(start) = self.launch_fold(&a) else {
            return Ok(false);
        };
        let (Some(l), Some(op), Some(r)) = (
            cond.child_by_field_name("left"),
            cond.child_by_field_name("operator"),
            cond.child_by_field_name("right"),
        ) else {
            return Ok(false);
        };
        if cond.kind() != "binary_expression" || text(l, self.src) != name {
            return Ok(false);
        }
        let (Some(bound), Some(update)) =
            (self.loop_const_value(r)?, self.loop_update(upd, &name)?)
        else {
            return Ok(false);
        };
        let (update, operand_ty) = update;
        let trip = Trip {
            start,
            bound,
            update,
            operand_ty,
        };
        let Some(values) = self.constant_trips(n, op, ty, trip)? else {
            return Ok(false);
        };
        self.unroll_values(n, (&name, ty), body, values, out)?;
        Ok(true)
    }

    /// The counter values a constant `for` takes, in order; `None` when the loop's condition is not a comparison this models.
    fn constant_trips(
        &mut self,
        n: Node<'_>,
        op: Node<'_>,
        ty: ElementKind,
        trip: Trip,
    ) -> R<Option<Vec<i128>>> {
        let Trip {
            start,
            bound: (bound, bound_ty),
            update,
            operand_ty,
        } = trip;
        // the counter has its type's range: an unsigned counter that steps below zero wraps (C), so `for (unsigned i = 3; i >= 0;
        // --i)` never ends and is refused by the trip limit below, not run as four trips; a bound outside the type's range
        // declines. The condition and a compound update work in C's common type of the two operands (a shift in the promoted
        // counter type)
        let range = super::int_range(ty);
        if range.is_some_and(|(lo, hi)| bound < lo || bound > hi) {
            return self.not_yet(n, "a loop bound outside the range of the counter's type");
        }
        let compare_ty = self.common_type(ty, bound_ty, n)?;
        let update_ty = if update.is_shift() {
            promote(ty)
        } else {
            self.common_type(ty, operand_ty, n)?
        };
        let update = update.converted(|k| wrap_to(update_ty, k));
        let bound = wrap_to(compare_ty, bound);
        let holds = |v: i128| match text(op, self.src) {
            "<" => Some(wrap_to(compare_ty, v) < bound),
            "<=" => Some(wrap_to(compare_ty, v) <= bound),
            ">" => Some(wrap_to(compare_ty, v) > bound),
            ">=" => Some(wrap_to(compare_ty, v) >= bound),
            "!=" => Some(wrap_to(compare_ty, v) != bound),
            _ => None,
        };
        let mut values = Vec::new();
        let mut v = start;
        while holds(v) == Some(true) {
            values.push(v);
            let next = update
                .apply(wrap_to(update_ty, v))
                .map(|x| wrap_to(ty, wrap_to(update_ty, x)));
            match next {
                Some(x) if values.len() <= MAX_TRIPS && x != v => v = x,
                _ => return self.endless_loop(n),
            }
        }
        if holds(v).is_none() {
            return Ok(None);
        }
        Ok(Some(values))
    }

    /// The refusal of a constant loop that runs past the trip limit or whose counter does not advance.
    fn endless_loop<T>(&self, n: Node<'_>) -> R<T> {
        self.not_yet(
            n,
            format!(
                "a constant loop of more than {MAX_TRIPS} trips (or one that does not advance)"
            ),
        )
    }

    /// One copy of the body per counter value, the counter bound as a constant.
    fn unroll_values(
        &mut self,
        n: Node<'_>,
        (name, ty): (&str, ElementKind),
        body: Node<'_>,
        values: Vec<i128>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        for value in values {
            let Ok(c) = i64::try_from(value) else {
                return self.not_yet(n, "a loop variable outside the 64-bit range");
            };
            self.flush(out);
            // the IR has no integer leaf narrower than `int`: such a value is an `int` converted to the counter's type
            let c = i128::from(c);
            let init = if super::pointer::byte_size(ty).is_some_and(|s| s < 4) {
                self.convert(
                    ScalarExpr::ConstInt(c, ElementKind::I32),
                    ElementKind::I32,
                    ty,
                    n,
                )?
            } else {
                ScalarExpr::ConstInt(c, ty)
            };
            let local = self.new_local(ty);
            out.push(Stmt::Let { local, init });
            self.scopes.push(HashMap::new());
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name.to_string(), Sym::Scalar(local, ty, Fixed::Counter));
            let b = self.block_of(body);
            self.scopes.pop();
            out.extend(b?.0);
        }
        Ok(())
    }
}
