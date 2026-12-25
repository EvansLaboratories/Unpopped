// SPDX-License-Identifier: MIT OR Apache-2.0
//! The loop statements of the walker: do, while, general and counted for (split out of `statements.rs`, ROADMAP U39 slice C2).

use super::loops_support::{exclusive_limit, has_continue};
use super::*;

/// A counted loop's counter and the direction its condition implies (`ne`: a `!=` condition, which names none).
#[derive(Clone, Copy)]
struct Counter<'a> {
    name: &'a str,
    ty: E,
    down: bool,
    ne: bool,
}

impl<'s, 't> Walker<'s, 't> {
    /// `do { body } while (c);` as `while (1) { body; if (!c) break; }`: the body runs once before the first test. A `continue` in
    /// the body (outside a nested loop) must still reach the test, so there the test leads every pass after the first.
    pub(super) fn do_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(c), Some(body)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("body"),
        ) else {
            return self.not_yet(n, "a `do` of an unexpected shape");
        };
        self.flush(out);
        if has_continue(body) {
            let body = self.block_of(body)?;
            let cond = self.condition(c)?;
            let lead = std::mem::take(&mut self.hoisted);
            let mut test = lead;
            test.push(self.break_unless(cond));
            self.emit_while_skipping_first(test, Vec::new(), body, out);
            return Ok(());
        }
        let mut body = self.block_of(body)?;
        let cond = self.condition(c)?;
        // the condition's own loads run at the end of every pass, after the body
        body.0.append(&mut self.hoisted);
        let test = self.break_unless(cond);
        body.0.push(test);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body,
        });
        Ok(())
    }

    pub(super) fn while_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(c), Some(body)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("body"),
        ) else {
            return self.not_yet(n, "a `while` of an unexpected shape");
        };
        let cond = self.condition(c)?;
        // taken now: the body's own statements flush `hoisted`, and must not flush the condition's loads
        let mut lead = std::mem::take(&mut self.hoisted);
        let mut body = self.block_of(body)?;
        if lead.is_empty() {
            out.push(Stmt::While { cond, body });
            return Ok(());
        }
        // The condition reads memory: it must be re-read every iteration, so `while (1) { loads; if (!c) break; body }`.
        lead.push(self.break_unless(cond));
        lead.append(&mut body.0);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body: Block(lead),
        });
        Ok(())
    }

    /// `if (!cond) break;`
    fn break_unless(&mut self, cond: ScalarExpr) -> Stmt {
        Stmt::If {
            cond: ScalarExpr::Select(
                Box::new(cond),
                Box::new(self.constant(0).0),
                Box::new(self.constant(1).0),
            ),
            then: Block(vec![Stmt::Break]),
            els: Block::default(),
        }
    }

    /// `#pragma unroll` and `#pragma unroll N`: a request to the emitter, never a meaning (`Stmt::For::unroll`). Any other
    /// directive is a typed decline.
    pub(super) fn pragma(&mut self, n: Node<'_>) -> R<()> {
        let directive = n
            .child_by_field_name("directive")
            .map(|d| text(d, self.src));
        let arg = n
            .child_by_field_name("argument")
            .map_or("", |a| text(a, self.src).trim());
        let mut words = arg.split_whitespace();
        if directive != Some("#pragma") || words.next() != Some("unroll") {
            return self.not_yet(n, format!("the directive `{}`", text(n, self.src).trim()));
        }
        self.pending_unroll = match (words.next(), words.next()) {
            (None, _) => Unroll::Full,
            (Some(c), None) => match super::scalars::plain_count(c) {
                Some(0) | None => {
                    return self
                        .not_yet(n, "a `#pragma unroll` count that is not a positive literal");
                }
                Some(1) => Unroll::None,
                Some(k) => Unroll::Count(k),
            },
            _ => return self.not_yet(n, "a `#pragma unroll` with trailing text"),
        };
        Ok(())
    }

    pub(super) fn for_statement(
        &mut self,
        n: Node<'_>,
        out: &mut Vec<Stmt>,
        unroll: Unroll,
    ) -> R<()> {
        // each form lifts the initializer itself, so what a rejected attempt queued is dropped
        let mark = (self.hoisted.len(), self.locals.len());
        let Some(shape) = self.counted_for(n)? else {
            self.rewind(mark);
            if self.constant_for(n, out)? {
                return Ok(());
            }
            self.rewind(mark);
            if self.general_for(n, out)? {
                return Ok(());
            }
            return self.not_yet(
                n,
                "a `for` that is not a counted loop `for (T i = a; i < b; i += s)`",
            );
        };
        let (name, ty, start, end, step, body) = shape;
        // the start is evaluated once, before the loop: its loads go before the `For`
        self.flush(out);
        let inputs = self.loop_inputs(n, &name);
        let local = self.new_local(ty);
        self.scopes.push(HashMap::new());
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Scalar(local, ty, Fixed::Counter));
        let body = self.block_of(body);
        self.scopes.pop();
        let body = body?;
        if super::loop_writes::writes_any(&body, &inputs) {
            return self.not_yet(
                n,
                "a loop bound or step that names a variable the function assigns",
            );
        }
        out.push(Stmt::For {
            local,
            start,
            end,
            step,
            unroll,
            body,
        });
        Ok(())
    }

    /// Drops the statements and locals queued since `mark`.
    fn rewind(&mut self, (hoisted, locals): (usize, usize)) {
        self.hoisted.truncate(hoisted);
        self.locals.truncate(locals);
    }

    /// The condition (an absent one is true), the loads it hoists, the body and the update of a general `for`, lifted in that
    /// order.
    pub(super) fn general_for_parts(
        &mut self,
        cond: Option<Node<'_>>,
        upd: Option<Node<'_>>,
        body: Node<'_>,
    ) -> R<(ScalarExpr, Vec<Stmt>, Block, Vec<Stmt>)> {
        let cond = match cond {
            Some(c) => self.condition(c)?,
            None => ScalarExpr::ConstInt(1, E::I32),
        };
        let lead = std::mem::take(&mut self.hoisted);
        let body = self.block_of(body)?;
        let mut update = Vec::new();
        if let Some(upd) = upd {
            self.effect(upd, &mut update)?;
            self.flush(&mut update);
        }
        Ok((cond, lead, body, update))
    }

    /// `while (cond) body`; when the condition reads memory it is re-read every pass, `while (1) { loads; if (!c) break; body }`.
    pub(super) fn emit_while(
        &mut self,
        cond: ScalarExpr,
        mut lead: Vec<Stmt>,
        mut body: Block,
        out: &mut Vec<Stmt>,
    ) {
        if lead.is_empty() {
            out.push(Stmt::While { cond, body });
            return;
        }
        // the condition reads memory: re-read it every pass, `while (1) { loads; if (!c) break; body }`
        lead.push(self.break_unless(cond));
        lead.append(&mut body.0);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body: Block(lead),
        });
    }

    /// Any other `for (init; cond; update) body` (`k <<= 1`, `i = 0`, two counters, an absent part), as
    /// `init; while (cond) { body; update }` in a scope of its own. A body with a `continue` of its own must still run the
    /// update, so there the update leads each pass after the first: `first = 1; while (1) { if (!first) { update } first = 0;
    /// if (!cond) break; body }`. `false` when the update is not an expression this can run.
    pub(super) fn general_for(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<bool> {
        let Some(body) = n.child_by_field_name("body") else {
            return Ok(false);
        };
        let upd = n.child_by_field_name("update");
        if upd.is_some_and(|u| {
            !matches!(
                u.kind(),
                "assignment_expression" | "update_expression" | "comma_expression"
            )
        }) {
            return Ok(false);
        }
        self.flush(out);
        self.scopes.push(HashMap::new());
        let built = self.for_initializer(n, out).and_then(|()| {
            let cond = n.child_by_field_name("condition");
            self.general_for_parts(cond, upd, body)
        });
        self.scopes.pop();
        let (cond, mut lead, mut body_block, mut update) = built?;
        if has_continue(body) && !update.is_empty() {
            lead.push(self.break_unless(cond));
            self.emit_while_skipping_first(update, lead, body_block, out);
        } else {
            body_block.0.append(&mut update);
            self.emit_while(cond, lead, body_block, out);
        }
        Ok(true)
    }

    /// The initializer of a general `for`: a declaration (of any number of names) or an expression, run before the loop.
    fn for_initializer(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let Some(init) = n.child_by_field_name("initializer") else {
            return Ok(());
        };
        if init.kind() == "declaration" {
            self.declaration(init, out)?;
        } else {
            self.effect(init, out)?;
        }
        self.flush(out);
        Ok(())
    }

    /// `first = 1; while (1) { if (!first) { skipped } first = 0; lead; body }`: what `skipped` holds runs at the start of
    /// every pass after the first, which a `continue` cannot jump over.
    fn emit_while_skipping_first(
        &mut self,
        skipped: Vec<Stmt>,
        mut lead: Vec<Stmt>,
        mut body: Block,
        out: &mut Vec<Stmt>,
    ) {
        let first = self.new_local(E::I32);
        let (zero, one) = (
            ScalarExpr::ConstInt(0, E::I32),
            ScalarExpr::ConstInt(1, E::I32),
        );
        out.push(Stmt::Let {
            local: first,
            init: one.clone(),
        });
        let mut pass = vec![
            Stmt::If {
                cond: ScalarExpr::Select(
                    Box::new(ScalarExpr::Local(first)),
                    Box::new(zero.clone()),
                    Box::new(one),
                ),
                then: Block(skipped),
                els: Block::default(),
            },
            Stmt::Assign {
                local: first,
                value: zero,
            },
        ];
        pass.append(&mut lead);
        pass.append(&mut body.0);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body: Block(pass),
        });
    }

    /// The bound and the operator of a counted loop's condition `counter OP bound` (`<`, `<=`, `>`, `>=`, `!=`); `None` for any
    /// other condition.
    pub(super) fn counted_condition<'n>(
        &self,
        cond: Node<'n>,
        name: &str,
    ) -> Option<(Node<'n>, &'s str)> {
        let (Some(b), Some(op)) = (
            cond.child_by_field_name("right"),
            cond.child_by_field_name("operator"),
        ) else {
            return None;
        };
        let lhs_is_counter = cond
            .child_by_field_name("left")
            .is_some_and(|l| text(l, self.src) == name);
        let op = text(op, self.src);
        let down = matches!(op, ">" | ">=");
        if cond.kind() != "binary_expression"
            || !(matches!(op, "<" | "<=" | "!=") || down)
            || !lhs_is_counter
        {
            return None;
        }
        Some((b, op))
    }

    /// C compares a signed counter with an unsigned bound as unsigned: a count down, or a start not known to be
    /// non-negative, is left to the paths that evaluate the condition that way.
    fn compares_unsigned(
        &mut self,
        ty: E,
        bt: E,
        b: Node<'_>,
        down: bool,
        start: &ScalarExpr,
    ) -> R<bool> {
        let signed = |t: E| int_range(t).is_some_and(|(lo, _)| lo < 0);
        Ok(signed(ty)
            && int_range(bt).is_some()
            && !signed(self.common_type(ty, bt, b)?)
            && (down || !self.launch_fold(start).is_some_and(|v| v >= 0)))
    }

    /// Whether converting the bound to the counter's type can change the comparison C makes. C compares in the common type of the
    /// counter and the bound; the counted `For` compares in the counter's, so the two agree only if every value the bound can have,
    /// seen in the common type, is a value of the counter's type. A bound of a wider or an unsigned type (`int i < unsigned n`,
    /// `unsigned i < unsigned long long n`) can be above the counter's maximum and would wrap, to fewer iterations than C runs
    /// (none at all for a bound of exactly `2^32`). A constant that fits is exact. Signed with signed is left alone: past the
    /// counter's maximum the C loop overflows a signed integer, which is the program's own undefined behaviour.
    fn bound_may_wrap(&mut self, ty: E, bt: E, be: &ScalarExpr, b: Node<'_>) -> R<bool> {
        let (Some((tlo, thi)), Some((blo, bhi))) = (int_range(ty), int_range(bt)) else {
            return Ok(false);
        };
        if tlo < 0 && blo < 0 {
            return Ok(false);
        }
        if self
            .launch_fold(be)
            .is_some_and(|v| (tlo..=thi).contains(&v))
        {
            return Ok(false);
        }
        let common = self.common_type(ty, bt, b)?;
        let Some((clo, chi)) = int_range(common) else {
            return Ok(false);
        };
        // the bound's values in the common type: its own range if that fits there, else any value of the common type (a wrap)
        let (slo, shi) = if blo >= clo && bhi <= chi {
            (blo, bhi)
        } else {
            (clo, chi)
        };
        Ok(slo < tlo || shi > thi)
    }

    /// The update's step and the direction it counts. A `!=` condition names no direction, so the update's decides: up
    /// is tried first, then down (an unsigned counter never counts down).
    fn counted_step(
        &mut self,
        upd: Node<'_>,
        counter: &Counter<'_>,
        assigned: &HashSet<String>,
    ) -> R<Option<(ScalarExpr, bool)>> {
        let Counter { name, ty, down, ne } = *counter;
        let step = self.for_step(upd, name, ty, down, assigned)?;
        if ne && step.is_none() && int_range(ty).is_none_or(|(lo, _)| lo != 0) {
            let step = self.for_step(upd, name, ty, true, assigned)?;
            return Ok(step.map(|s| (s, true)));
        }
        Ok(step.map(|s| (s, down)))
    }

    /// The pieces of `for (T i = a; i < b; i += s) body`, or `None` for any other shape.
    #[allow(
        clippy::type_complexity,
        reason = "the tuple is the pieces of a counted for loop, read once by its single caller; a named struct would add a type for one use"
    )]
    pub(super) fn counted_for<'n>(
        &mut self,
        n: Node<'n>,
    ) -> R<Option<(String, E, ScalarExpr, ScalarExpr, ScalarExpr, Node<'n>)>> {
        let Some((init, cond, upd, body)) = for_parts(n) else {
            return Ok(None);
        };
        let Some((name, ty, a)) = self.for_init(init)? else {
            return Ok(None);
        };
        // C steps a counter narrower than `int` in `int` and converts back, which a counted `For` cannot say
        if super::pointer::byte_size(ty).is_some_and(|s| s < 4) {
            return Ok(None);
        }
        let Some((b, op)) = self.counted_condition(cond, &name) else {
            return Ok(None);
        };
        // `i < b` and `i <= b` count up; `i > b` and `i >= b` count down (a signed counter only: an unsigned `i >= 0` never ends in C)
        let down = matches!(op, ">" | ">=");
        // `i != b`: the direction is the update's (`i++`/`i += s` up, `i--`/`i -= s` down). The IR stops when the counter is no
        // longer below (above) `b`; C stops only on reaching it, so the two agree wherever the C loop ends at all.
        let ne = op == "!=";
        if down && int_range(ty).is_some_and(|(lo, _)| lo == 0) {
            return Ok(None);
        }
        let assigned = self.loop_assigned(n);
        let after_start = self.hoisted.len();
        let Some((step, down)) = self.counted_step(
            upd,
            &Counter {
                name: &name,
                ty,
                down,
                ne,
            },
            &assigned,
        )?
        else {
            return Ok(None);
        };
        let counter = Counter {
            name: &name,
            ty,
            down,
            ne,
        };
        let Some(be) = self.counted_limit((b, op), &counter, (&a, &assigned), after_start)? else {
            return Ok(None);
        };
        Ok(Some((name, ty, a, be, step, body)))
    }

    /// The exclusive upper (lower) limit of a counted loop's bound `b`, or `None` where the general path must run the loop: a bound
    /// that reads memory, an unsigned comparison that is not the counter's, a bound that may wrap, or a `!=` loop both of whose ends
    /// are known now. `start` is the counter's first value, `assigned` what the loop body assigns.
    fn counted_limit(
        &mut self,
        (b, op): (Node<'_>, &str),
        counter: &Counter<'_>,
        (start, assigned): (&ScalarExpr, &HashSet<String>),
        after_start: usize,
    ) -> R<Option<ScalarExpr>> {
        let (ty, down, ne) = (counter.ty, counter.down, counter.ne);
        self.require_invariant(b, assigned)?;
        let (be, bt) = self.expr(b)?;
        // a bound or step that reads memory is read again on every iteration, which a `For` does not do: the general path does
        if self.hoisted.len() > after_start {
            return Ok(None);
        }
        if self.compares_unsigned(ty, bt, b, down, start)? {
            return Ok(None);
        }
        if self.bound_may_wrap(ty, bt, &be, b)? {
            return Ok(None);
        }
        let be = self.convert(be, bt, ty, b)?;
        // a `!=` loop whose start and bound are both known now is left to the constant-loop path, which runs it as C does and
        // declines one that never ends; the IR's stop-when-past refinement is only for bounds known at run time
        if ne && self.launch_fold(start).is_some() && self.launch_fold(&be).is_some() {
            return Ok(None);
        }
        Ok(Some(exclusive_limit(op, be, ty)))
    }
}

/// A `for` statement's initializer, condition, update and body, or `None` when any of the four is absent.
fn for_parts(n: Node<'_>) -> Option<(Node<'_>, Node<'_>, Node<'_>, Node<'_>)> {
    Some((
        n.child_by_field_name("initializer")?,
        n.child_by_field_name("condition")?,
        n.child_by_field_name("update")?,
        n.child_by_field_name("body")?,
    ))
}
