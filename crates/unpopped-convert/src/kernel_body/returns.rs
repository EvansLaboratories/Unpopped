// SPDX-License-Identifier: MIT OR Apache-2.0
//! `return` inside an inlined function (ROADMAP U19 slice 4e). A callee's `return`s must all be in **tail position**: the last
//! statement of the body, or the last statement of the block of a top-level `if (c) { ...; return; }` with no `else`. Such an
//! `if` becomes an `If` whose `else` branch is **the rest of the function**, so control never leaves by any path but the
//! structured one; the value of a `return e;` is assigned to one result local, declared (zero) before the body. A final
//! `if (c) { ... } else { ... }` that returns lifts as an `If`, each arm held to the same rules (so `else if` chains and nested
//! tail forms lift). A `return` inside a loop or a nested block, and one followed by more statements, decline by name. A callee
//! that returns a vector has one result local per lane.

use super::structs::StructInst;
use super::{R, Walker};
use std::collections::HashMap;
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, Stmt};
use unpopped_vocab::ElementKind as E;

/// A callee's return type, other than `void`.
#[derive(Clone)]
pub(super) enum RetTy {
    Scalar(E),
    Vector(E, u8),
    /// A struct, by name: the result is one instance every `return` copies into.
    Struct(String),
}

/// The locals a callee's `return` assigns: one, or one per lane of a vector.
#[derive(Clone)]
pub(super) enum Slot {
    Scalar(u32, E),
    Vector([u32; 4], E, u8),
    Struct(Rc<StructInst>),
}

/// The value of an inlined call.
pub(super) enum Returned {
    Scalar(ScalarExpr, E),
    Vector(Vec<ScalarExpr>),
    Struct(Rc<StructInst>),
}

impl Slot {
    fn value(self) -> Returned {
        match self {
            Slot::Scalar(l, t) => Returned::Scalar(ScalarExpr::Local(l), t),
            Slot::Struct(inst) => Returned::Struct(inst),
            Slot::Vector(ls, _, n) => Returned::Vector(
                ls[..usize::from(n)]
                    .iter()
                    .map(|l| ScalarExpr::Local(*l))
                    .collect(),
            ),
        }
    }
}

/// The statements of a block (or the one statement standing in for it).
fn stmts_of(n: Node<'_>) -> Vec<Node<'_>> {
    if n.kind() == "compound_statement" {
        let mut c = n.walk();
        n.named_children(&mut c).collect()
    } else {
        vec![n]
    }
}

/// `if (c) { ...; return ...; }` with no `else`.
fn is_tail_return_if(n: Node<'_>) -> bool {
    if n.kind() != "if_statement" || n.child_by_field_name("alternative").is_some() {
        return false;
    }
    let Some(cons) = n.child_by_field_name("consequence") else {
        return false;
    };
    stmts_of(cons)
        .last()
        .is_some_and(|l| l.kind() == "return_statement")
}

/// An `if` with an `else` that returns somewhere, standing as the last statement of its block.
fn is_final_branch(n: Node<'_>) -> bool {
    n.kind() == "if_statement"
        && n.child_by_field_name("alternative").is_some()
        && contains_return(n)
}

/// The statements of an `else` clause (the clause wraps one statement or block).
fn else_stmts(n: Node<'_>) -> Vec<Node<'_>> {
    n.child_by_field_name("alternative")
        .and_then(|a| a.named_child(0))
        .map(stmts_of)
        .unwrap_or_default()
}

/// The call of `return f(...);`, which a `void` function may write when `f` is `void` too.
pub(super) fn returned_call(n: Node<'_>) -> Option<Node<'_>> {
    n.named_child(0).filter(|v| v.kind() == "call_expression")
}

fn contains_return(n: Node<'_>) -> bool {
    if n.kind() == "return_statement" {
        return true;
    }
    let mut c = n.walk();
    n.named_children(&mut c).any(contains_return)
}

impl<'s, 't> Walker<'s, 't> {
    /// Every `return` of the callee is in tail position and carries a value iff the function is not `void`.
    pub(super) fn check_returns(&self, body: Node<'_>, has_value: bool) -> R<()> {
        self.check_seq(&stmts_of(body), has_value)
    }

    fn check_seq(&self, seq: &[Node<'_>], has_value: bool) -> R<()> {
        for (i, n) in seq.iter().enumerate() {
            match n.kind() {
                "return_statement" => {
                    if i + 1 != seq.len() {
                        return self.not_yet(
                            *n,
                            "a `return` followed by more statements in an inlined function",
                        );
                    }
                    if has_value != (n.named_child_count() > 0)
                        && (has_value || returned_call(*n).is_none())
                    {
                        return self.not_yet(
                            *n,
                            "a `return` whose value does not match the function's type",
                        );
                    }
                }
                _ if is_tail_return_if(*n) => {
                    let cons = n
                        .child_by_field_name("consequence")
                        .expect("checked by is_tail_return_if");
                    self.check_seq(&stmts_of(cons), has_value)?;
                    return self.check_seq(&seq[i + 1..], has_value);
                }
                _ if i + 1 == seq.len() && is_final_branch(*n) => {
                    let cons = n
                        .child_by_field_name("consequence")
                        .expect("an `if` has a consequence");
                    self.check_seq(&stmts_of(cons), has_value)?;
                    return self.check_seq(&else_stmts(*n), has_value);
                }
                _ if contains_return(*n) => {
                    return self.not_yet(
                        *n,
                        "a `return` inside a loop, a nested block or an `if`/`else` of an inlined function (only a final `return` or a tail `if (c) { ...; return; }` lifts)",
                    );
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The result locals of a callee returning `ty`, declared zero in `out`.
    fn result_slot(&mut self, ty: RetTy, at: Node<'_>, out: &mut Vec<Stmt>) -> R<Slot> {
        let (elem, n) = match ty {
            RetTy::Scalar(t) => (t, 1),
            RetTy::Vector(t, n) => (t, n),
            RetTy::Struct(sname) => {
                return Ok(Slot::Struct(self.new_struct(&sname, "result", at, out)?));
            }
        };
        let mut ls = [0u32; 4];
        for l in ls.iter_mut().take(usize::from(n)) {
            *l = self.new_local(elem);
            let init = self.zero_of(elem, at)?;
            out.push(Stmt::Let { local: *l, init });
        }
        Ok(match ty {
            RetTy::Scalar(t) => Slot::Scalar(ls[0], t),
            RetTy::Vector(t, n) => Slot::Vector(ls, t, n),
            RetTy::Struct(_) => unreachable!("a struct result returned above"),
        })
    }

    /// The callee's statements into `out`; its `return` value, if any, in the result locals.
    pub(super) fn callee_body(
        &mut self,
        body: Node<'_>,
        ret_ty: Option<RetTy>,
        out: &mut Vec<Stmt>,
    ) -> R<Option<Returned>> {
        let has_value = ret_ty.is_some();
        let res = match ret_ty {
            Some(t) => Some(self.result_slot(t, body, out)?),
            None => None,
        };
        if let Some(Slot::Scalar(l, _)) = res
            && self.bools.returning
        {
            self.bools.locals.insert(l);
        }
        // every `return` in tail position: the structured form. Otherwise (a `return` in a loop, in a nested block, or followed by
        // statements) the flag form: `done` is set by a `return`, which also breaks out of the open loops; what follows a statement
        // that may have returned runs under `if (done == 0)`
        let flag = self.check_returns(body, has_value).is_err();
        self.scopes.push(HashMap::new());
        let r = if flag {
            let done = self.new_local(E::I32);
            out.push(Stmt::Let {
                local: done,
                init: ScalarExpr::ConstInt(0, E::I32),
            });
            let saved = (self.flag_ret.replace((res.clone(), done)), self.loop_depth);
            self.loop_depth = 0;
            let r = self.flag_seq(&stmts_of(body), out);
            self.flag_ret = saved.0;
            self.loop_depth = saved.1;
            r
        } else {
            let saved = (self.flag_ret.take(), self.loop_depth);
            let r = self.callee_seq(&stmts_of(body), &res, out);
            self.flag_ret = saved.0;
            self.loop_depth = saved.1;
            r
        };
        self.scopes.pop();
        r.map(|()| res.map(Slot::value))
    }

    /// A statement sequence of a flagged callee: a `return` ends it, and what follows a statement that may have returned runs
    /// only while `done` is clear.
    pub(super) fn flag_seq(&mut self, seq: &[Node<'_>], out: &mut Vec<Stmt>) -> R<()> {
        for (i, n) in seq.iter().enumerate() {
            self.stmt(*n, out)?;
            if n.kind() == "return_statement" {
                return Ok(());
            }
            if !contains_return(*n) {
                continue;
            }
            let rest = &seq[i + 1..];
            if rest.iter().all(|r| matches!(r.kind(), "comment" | ";")) {
                return Ok(());
            }
            let (_, done) = self.flag_ret.clone().expect("in a flagged callee");
            let mut then = Vec::new();
            self.scopes.push(HashMap::new());
            let r = self.flag_seq(rest, &mut then);
            self.scopes.pop();
            r?;
            out.push(Stmt::If {
                cond: ScalarExpr::Binary(
                    unpopped::ir::BinaryOp::CmpEq,
                    Box::new(ScalarExpr::Local(done)),
                    Box::new(ScalarExpr::ConstInt(0, E::I32)),
                ),
                then: Block(then),
                els: Block(Vec::new()),
            });
            return Ok(());
        }
        Ok(())
    }

    /// `return e;` of a flagged callee: the result local, the flag, and a `break` out of the loop it is in.
    pub(super) fn flag_return(&mut self, r: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        let (res, done) = self.flag_ret.clone().expect("in a flagged callee");
        match (res, r.named_child(0)) {
            (Some(slot), Some(v)) => self.assign_result(slot, v, out)?,
            (None, None) => {}
            (None, Some(v)) if v.kind() == "call_expression" => {
                self.call_statement(v, out)?;
                self.flush(out);
            }
            _ => {
                return self.not_yet(
                    r,
                    "a `return` whose value does not match the function's type",
                );
            }
        }
        out.push(Stmt::Assign {
            local: done,
            value: ScalarExpr::ConstInt(1, E::I32),
        });
        if self.loop_depth > 0 {
            out.push(Stmt::Break);
        }
        Ok(())
    }

    /// After a loop of a flagged callee that holds a `return`: an enclosing loop must stop too.
    pub(super) fn flag_after_loop(&self, n: Node<'_>, out: &mut Vec<Stmt>) {
        if let Some((_, done)) = self.flag_ret
            && self.loop_depth > 0
            && contains_return(n)
        {
            out.push(Stmt::If {
                cond: ScalarExpr::Binary(
                    unpopped::ir::BinaryOp::CmpNe,
                    Box::new(ScalarExpr::Local(done)),
                    Box::new(ScalarExpr::ConstInt(0, E::I32)),
                ),
                then: Block(vec![Stmt::Break]),
                els: Block(Vec::new()),
            });
        }
    }

    fn callee_seq(&mut self, seq: &[Node<'_>], res: &Option<Slot>, out: &mut Vec<Stmt>) -> R<()> {
        for (i, n) in seq.iter().enumerate() {
            if n.kind() == "return_statement" {
                return self.callee_return(*n, res, out);
            }
            if is_tail_return_if(*n) {
                return self.callee_tail_if(*n, &seq[i + 1..], res, out);
            }
            if i + 1 == seq.len() && is_final_branch(*n) {
                return self.callee_if_else(*n, res, out);
            }
            self.stmt(*n, out)?;
        }
        Ok(())
    }

    /// `if (c) { A; return; } rest` as `if (c) { A } else { rest }`.
    fn callee_tail_if(
        &mut self,
        n: Node<'_>,
        rest: &[Node<'_>],
        res: &Option<Slot>,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (Some(c), Some(cons)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
        ) else {
            return self.not_yet(n, "an `if` of an unexpected shape");
        };
        let cond = self.condition(c)?;
        self.flush(out);
        let mut then = self.callee_block(&stmts_of(cons), res)?;
        if self.callee_exits_kernel && res.is_none() {
            // `if (c) { A; return; } rest` as `if (c) { A; return; }` then `rest`: the return ends the kernel, so `rest` (a warp
            // shuffle may follow) is not inside a branch
            then.push(Stmt::Return);
            out.push(Stmt::If {
                cond,
                then: Block(then),
                els: Block(Vec::new()),
            });
            return self.callee_seq(rest, res, out);
        }
        let els = self.callee_block(rest, res)?;
        out.push(Stmt::If {
            cond,
            then: Block(then),
            els: Block(els),
        });
        Ok(())
    }

    /// A final `if (c) { A } else { B }` that returns: an `If` whose arms are the callee's tail forms.
    fn callee_if_else(&mut self, n: Node<'_>, res: &Option<Slot>, out: &mut Vec<Stmt>) -> R<()> {
        let (Some(c), Some(cons)) = (
            n.child_by_field_name("condition"),
            n.child_by_field_name("consequence"),
        ) else {
            return self.not_yet(n, "an `if` of an unexpected shape");
        };
        let cond = self.condition(c)?;
        self.flush(out);
        let then = self.callee_block(&stmts_of(cons), res)?;
        let els = self.callee_block(&else_stmts(n), res)?;
        out.push(Stmt::If {
            cond,
            then: Block(then),
            els: Block(els),
        });
        Ok(())
    }

    fn callee_block(&mut self, seq: &[Node<'_>], res: &Option<Slot>) -> R<Vec<Stmt>> {
        self.scopes.push(HashMap::new());
        let mut v = Vec::new();
        let r = self.callee_seq(seq, res, &mut v);
        self.scopes.pop();
        r.map(|()| v)
    }

    /// `return e;` as an assignment to the result local (a bare `return;` has no effect: control reaches the end).
    fn callee_return(&mut self, r: Node<'_>, res: &Option<Slot>, out: &mut Vec<Stmt>) -> R<()> {
        if res.is_none()
            && let Some(call) = returned_call(r)
        {
            self.call_statement(call, out)?;
            self.flush(out);
            return Ok(());
        }
        let (Some(slot), Some(v)) = (res.clone(), r.named_child(0)) else {
            return Ok(());
        };
        self.assign_result(slot, v, out)
    }

    /// `e` of `return e;` into the result locals (fresh, so no lane of `e` can read one).
    fn assign_result(&mut self, slot: Slot, v: Node<'_>, out: &mut Vec<Stmt>) -> R<()> {
        match slot {
            Slot::Scalar(local, ty) => {
                let (e, et) = self.expr(v)?;
                let boolean = self.bools.locals.contains(&local);
                let value = self.convert_c(e, (et, ty), boolean, v)?;
                out.append(&mut self.hoisted);
                out.push(Stmt::Assign { local, value });
            }
            Slot::Struct(inst) => {
                let from = self.struct_value(v, &inst.sname, out)?;
                self.copy_struct(&inst, &from, out)?;
            }
            Slot::Vector(ls, elem, n) => {
                let values = self.vector_value(v, (elem, n))?;
                out.append(&mut self.hoisted);
                for (&local, value) in ls.iter().zip(values) {
                    out.push(Stmt::Assign { local, value });
                }
            }
        }
        Ok(())
    }
}
