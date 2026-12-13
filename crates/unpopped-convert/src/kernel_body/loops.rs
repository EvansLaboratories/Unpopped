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

    /// The condition, the loads it hoists, the body and the update of a general `for`, lifted in that order.
    pub(super) fn general_for_parts(
        &mut self,
        cond: Node<'_>,
        upd: Node<'_>,
        body: Node<'_>,
    ) -> R<(ScalarExpr, Vec<Stmt>, Block, Vec<Stmt>)> {
        let cond = self.condition(cond)?;
        let lead = std::mem::take(&mut self.hoisted);
        let body = self.block_of(body)?;
        let mut update = Vec::new();
        self.effect(upd, &mut update)?;
        self.flush(&mut update);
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

    /// Any other `for (T i = a; cond; update) body` (`k <<= 1`, `j >>= 1`, a condition on a product), and
    /// `for (; cond; update) body` over a variable declared before it: `T i = a; while (cond) { body; update }`. A body with a
    /// `continue` of its own must still run the update, so there the update leads each pass after the first:
    /// `first = 1; while (1) { if (!first) { update } first = 0; if (!cond) break; body }`.
    /// `false` when the loop is not of either shape.
    pub(super) fn general_for(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<bool> {
        let (Some(cond), Some(upd), Some(body)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("update"),
            n.child_by_field_name("body"),
        ) else {
            return Ok(false);
        };
        if !matches!(
            upd.kind(),
            "assignment_expression" | "update_expression" | "comma_expression"
        ) {
            return Ok(false);
        }
        let declared = match n.child_by_field_name("initializer") {
            Some(init) => match self.for_init(init)? {
                Some(d) => Some(d),
                None => return Ok(false),
            },
            None => None,
        };
        self.flush(out);
        self.scopes.push(HashMap::new());
        if let Some((name, ty, a)) = declared {
            let local = self.new_local(ty);
            out.push(Stmt::Let { local, init: a });
            self.scopes
                .last_mut()
                .expect("a scope is open")
                .insert(name, Sym::Scalar(local, ty, Fixed::No));
        }
        let built = self.general_for_parts(cond, upd, body);
        self.scopes.pop();
        let (cond, lead, mut body, mut update) = built?;
        if has_continue(n.child_by_field_name("body").expect("checked above")) {
            self.emit_while_update_first(cond, lead, body, update, out);
        } else {
            body.0.append(&mut update);
            self.emit_while(cond, lead, body, out);
        }
        Ok(true)
    }

    /// The loop of a general `for` whose body has a `continue`: a `continue` starts the next pass, and every pass after the
    /// first begins with the update, then the condition's loads and test.
    fn emit_while_update_first(
        &mut self,
        cond: ScalarExpr,
        mut lead: Vec<Stmt>,
        mut body: Block,
        update: Vec<Stmt>,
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
                    Box::new(one.clone()),
                ),
                then: Block(update),
                els: Block::default(),
            },
            Stmt::Assign {
                local: first,
                value: zero.clone(),
            },
        ];
        pass.append(&mut lead);
        pass.push(Stmt::If {
            cond: ScalarExpr::Select(
                Box::new(cond),
                Box::new(self.constant(0).0),
                Box::new(self.constant(1).0),
            ),
            then: Block(vec![Stmt::Break]),
            els: Block::default(),
        });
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
        let mut down = down;
        let after_start = self.hoisted.len();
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
        // a bound or step that reads memory is read again on every iteration, which a `For` does not do: the general path does
        if self.hoisted.len() > after_start {
            return Ok(None);
        }
        if self.compares_unsigned(ty, bt, b, down, &a)? {
            return Ok(None);
        }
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
