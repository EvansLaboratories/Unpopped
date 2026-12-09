// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::Aggregate` and `ScalarExpr::Field` (ROADMAP U52, shape A1): aggregate-valued **expressions**. A field is
//! resolved by rewriting the expression, so the checker, the oracle and an emitter see only scalar expressions.
//!
//! The rewrite covers the value of a `Let`, `Assign`, `Store` or `MaskedStore`, an `If` condition and the by-value arguments of
//! a `Call`, `CallTuple` or `ExternCall`. An aggregate anywhere else (an index, a loop bound, a mask) stays where it is and type
//! inference refuses it. There is no aggregate local, no whole-aggregate assignment and no memory layout for one: an aggregate
//! is held as a [`LocalGroup`](crate::kernel::LocalGroup) of locals, and is stored or loaded field by field.

use std::borrow::Cow;

use crate::ir::ScalarExpr;
use crate::kernel::{Block, CallArg, GroupKind, KernelFn, Stmt};
use crate::types::map_children;

impl KernelFn {
    /// This function with every resolvable [`ScalarExpr::Field`] replaced by the expression of that field; `self` when there
    /// is nothing to replace. A backend calls this before it reads the statements.
    #[must_use]
    pub fn resolve_aggregates(&self) -> Cow<'_, Self> {
        let mut body = self.body.clone();
        if !block(&mut body) {
            return Cow::Borrowed(self);
        }
        let mut out = self.clone();
        out.body = body;
        Cow::Owned(out)
    }

    /// The value of group `group` as an aggregate expression over its locals, nested as its kind is; `None` for a group this
    /// function has not.
    #[must_use]
    pub fn group_value(&self, group: u32) -> Option<ScalarExpr> {
        let g = self.groups.get(group as usize)?;
        value_of(&g.kind, &g.locals)
    }
}

/// The aggregate over `locals`, the leaf locals of a group of `kind`.
fn value_of(kind: &GroupKind, locals: &[u32]) -> Option<ScalarExpr> {
    let GroupKind::Nested { fields } = kind else {
        return Some(ScalarExpr::Aggregate(
            locals.iter().map(|&l| ScalarExpr::Local(l)).collect(),
        ));
    };
    let mut rest = locals;
    let mut out = Vec::with_capacity(fields.len());
    for f in fields {
        let n = f.inner.as_ref().map_or(1, |i| i.locals as usize);
        let (mine, later) = rest.split_at_checked(n)?;
        rest = later;
        out.push(match &f.inner {
            Some(i) => value_of(&i.kind, mine)?,
            None => ScalarExpr::Local(*mine.first()?),
        });
    }
    Some(ScalarExpr::Aggregate(out))
}

/// Field `i` of `x`, or `None` when `x` is not an aggregate with that field.
fn project(x: &ScalarExpr, i: u32) -> Option<ScalarExpr> {
    match x {
        ScalarExpr::Aggregate(fields) => fields.get(i as usize).cloned(),
        ScalarExpr::Select(c, a, b) => Some(ScalarExpr::Select(
            c.clone(),
            Box::new(project(a, i)?),
            Box::new(project(b, i)?),
        )),
        _ => None,
    }
}

/// Resolve the fields in `e`, children first; `true` in `changed` when one was.
fn resolve(e: &ScalarExpr, changed: &mut bool) -> ScalarExpr {
    let mapped =
        map_children(e, &mut |c| Ok::<_, ()>(resolve(c, changed))).unwrap_or_else(|()| e.clone());
    if let ScalarExpr::Field(x, i) = &mapped {
        if let Some(f) = project(x, *i) {
            *changed = true;
            return f;
        }
    }
    mapped
}

fn rewrite(e: &mut ScalarExpr) -> bool {
    let mut changed = false;
    let out = resolve(e, &mut changed);
    if changed {
        *e = out;
    }
    changed
}

fn args(list: &mut [CallArg]) -> bool {
    let mut changed = false;
    for a in list {
        match a {
            CallArg::Scalar(e) => changed |= rewrite(e),
            CallArg::Struct(es) => {
                for e in es {
                    changed |= rewrite(e);
                }
            }
            _ => {}
        }
    }
    changed
}

fn block(b: &mut Block) -> bool {
    let mut changed = false;
    for st in &mut b.0 {
        changed |= statement(st);
    }
    changed
}

fn statement(st: &mut Stmt) -> bool {
    match st {
        Stmt::Let { init: e, .. }
        | Stmt::Assign { value: e, .. }
        | Stmt::Store { value: e, .. }
        | Stmt::MaskedStore { value: e, .. } => rewrite(e),
        Stmt::If {
            cond, then, els, ..
        } => rewrite(cond) | block(then) | block(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => block(body),
        Stmt::Call { args: a, .. } | Stmt::CallTuple { args: a, .. } => args(a),
        Stmt::ExternCall { args: a, .. } => {
            let mut changed = false;
            for e in a {
                changed |= rewrite(e);
            }
            changed
        }
        _ => false,
    }
}
