// SPDX-License-Identifier: MIT OR Apache-2.0
//! The loop statements of the walker: do, while, general and counted for (split out of `statements.rs`, ROADMAP U39 slice C2).

use super::loops_support::{exclusive_limit, has_continue};
use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// `do { body } while (c);` as `while (1) { body; if (!c) break; }`: the body runs once before the first test. A `continue` in
    /// the body (outside a nested loop) would skip the test at the end, so it declines.
    pub(super) fn do_statement(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(c), Some(body)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("body"),
        ) else {
            return self.not_yet(n, "a `do` of an unexpected shape");
        };
        if has_continue(body) {
            return self.not_yet(
                n,
                "a `continue` in a `do`/`while` body (it must still test the condition)",
            );
        }
        self.flush(out);
        let mut body = self.block_of(body)?;
        let cond = self.condition(c)?;
        // the condition's own loads run at the end of every pass, after the body
        body.0.append(&mut self.hoisted);
        let (zero, _) = self.constant(0);
        body.0.push(Stmt::If {
            cond: ScalarExpr::Select(Box::new(cond), Box::new(zero), Box::new(self.constant(1).0)),
            then: Block(vec![Stmt::Break]),
            els: Block::default(),
        });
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
        let (zero, _) = self.constant(0);
        lead.push(Stmt::If {
            cond: ScalarExpr::Select(
                Box::new(cond),
                Box::new(zero.clone()),
                Box::new(self.constant(1).0),
            ),
            then: Block(vec![Stmt::Break]),
            els: Block::default(),
        });
        lead.append(&mut body.0);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body: Block(lead),
        });
        Ok(())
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
            (Some(c), None) => match c.parse::<u32>() {
                Ok(0) | Err(_) => {
                    return self
                        .not_yet(n, "a `#pragma unroll` count that is not a positive literal");
                }
                Ok(1) => Unroll::None,
                Ok(k) => Unroll::Count(k),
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
        let Some(shape) = self.counted_for(n)? else {
            if self.constant_for(n, out)? {
                return Ok(());
            }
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
        let local = self.new_local(ty);
        self.scopes.push(HashMap::new());
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Scalar(local, ty, Fixed::Counter));
        let body = self.block_of(body);
        self.scopes.pop();
        out.push(Stmt::For {
            local,
            start,
            end,
            step,
            unroll,
            body: body?,
        });
        Ok(())
    }

    /// The condition, the loads it hoists, and the body with the update appended, of a general `for`.
    pub(super) fn general_for_parts(
        &mut self,
        cond: Node<'_>,
        upd: Node<'_>,
        body: Node<'_>,
    ) -> R<(ScalarExpr, Vec<Stmt>, Block)> {
        let cond = self.condition(cond)?;
        let lead = std::mem::take(&mut self.hoisted);
        let mut body = self.block_of(body)?;
        let mut update = Vec::new();
        if upd.kind() == "assignment_expression" {
            self.assignment(upd, &mut update)?;
        } else {
            self.update(upd, &mut update)?;
        }
        self.flush(&mut update);
        body.0.append(&mut update);
        Ok((cond, lead, body))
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
        lead.push(Stmt::If {
            cond: ScalarExpr::Select(
                Box::new(cond),
                Box::new(self.constant(0).0),
                Box::new(self.constant(1).0),
            ),
            then: Block(vec![Stmt::Break]),
            els: Block::default(),
        });
        lead.append(&mut body.0);
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body: Block(lead),
        });
    }

    /// Any other `for (T i = a; cond; update) body` (`k <<= 1`, `j >>= 1`, a condition on a product): `T i = a; while (cond) { body;
    /// update }`. A `continue` in the body would skip the update, so a body with one (outside a nested loop) is left to decline.
    /// `false` when the loop is not of that shape.
    pub(super) fn general_for(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<bool> {
        let (Some(init), Some(cond), Some(upd), Some(body)) = (
            n.child_by_field_name("initializer"),
            n.child_by_field_name("condition"),
            n.child_by_field_name("update"),
            n.child_by_field_name("body"),
        ) else {
            return Ok(false);
        };
        if has_continue(body)
            || !matches!(upd.kind(), "assignment_expression" | "update_expression")
        {
            return Ok(false);
        }
        let Some((name, ty, a)) = self.for_init(init)? else {
            return Ok(false);
        };
        self.flush(out);
        let local = self.new_local(ty);
        out.push(Stmt::Let { local, init: a });
        self.scopes.push(HashMap::new());
        self.scopes
            .last_mut()
            .expect("a scope is open")
            .insert(name, Sym::Scalar(local, ty, Fixed::No));
        let built = self.general_for_parts(cond, upd, body);
        self.scopes.pop();
        let (cond, lead, body) = built?;
        self.emit_while(cond, lead, body, out);
        Ok(true)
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

    /// The pieces of `for (T i = a; i < b; i += s) body`, or `None` for any other shape.
    #[allow(
        clippy::type_complexity,
        reason = "the tuple is the pieces of a counted for loop, read once by its single caller; a named struct would add a type for one use"
    )]
    pub(super) fn counted_for<'n>(
        &mut self,
        n: Node<'n>,
    ) -> R<Option<(String, E, ScalarExpr, ScalarExpr, ScalarExpr, Node<'n>)>> {
        let (Some(init), Some(cond), Some(upd), Some(body)) = (
            n.child_by_field_name("initializer"),
            n.child_by_field_name("condition"),
            n.child_by_field_name("update"),
            n.child_by_field_name("body"),
        ) else {
            return Ok(None);
        };
        let Some((name, ty, a)) = self.for_init(init)? else {
            return Ok(None);
        };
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
        let mut down = down;
        let mut step = self.for_step(upd, &name, ty, down, &assigned)?;
        if ne && step.is_none() && int_range(ty).is_none_or(|(lo, _)| lo != 0) {
            down = true;
            step = self.for_step(upd, &name, ty, down, &assigned)?;
        }
        let Some(step) = step else {
            return Ok(None);
        };
        self.require_invariant(b, &assigned)?;
        let (be, bt) = self.expr(b)?;
        let be = self.convert(be, bt, ty, b)?;
        // a `!=` loop whose start and bound are both known now is left to the constant-loop path, which runs it as C does and
        // declines one that never ends; the IR's stop-when-past refinement is only for bounds known at run time
        if ne && self.launch_fold(&a).is_some() && self.launch_fold(&be).is_some() {
            return Ok(None);
        }
        let be = exclusive_limit(op, be, ty);
        Ok(Some((name, ty, a, be, step, body)))
    }
}
