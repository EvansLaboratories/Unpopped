// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::Aggregate` and `ScalarExpr::Field` (ROADMAP U52, shape A1): aggregate-valued **expressions**. A field is
//! resolved by rewriting the expression, so the checker, the oracle and an emitter see only scalar expressions.
//!
//! The rewrite covers the value of a `Let`, `Assign`, `Store` or `MaskedStore`, an `If` condition and the by-value arguments of
//! a `Call`, `CallTuple` or `ExternCall`. An aggregate anywhere else (an index, a loop bound, a mask) stays where it is and type
//! inference refuses it. An aggregate is held as a [`LocalGroup`] of locals: `Stmt::LetGroup`, `Stmt::AssignGroup` and
//! `Stmt::StoreAggregate` move a whole one and are rewritten here into one scalar statement per leaf; `Stmt::LoadGroup` reads
//! one from a buffer, declaring the group's locals. A malformed one is left in place for the checker to refuse.

use std::borrow::Cow;

use unpopped_vocab::ElementKind;

use crate::ir::ScalarExpr;
use crate::kernel::{
    AggregateMember, Block, CallArg, GroupKind, KernelFn, LocalDecl, LocalGroup, Place, Stmt,
};
use crate::types::map_children;

impl KernelFn {
    /// This function with every resolvable [`ScalarExpr::Field`] replaced by the expression of that field; `self` when there
    /// is nothing to replace. A backend calls this before it reads the statements.
    #[must_use]
    pub fn resolve_aggregates(&self) -> Cow<'_, Self> {
        let mut body = self.body.clone();
        let mut locals = Locals {
            groups: &self.groups,
            decls: self.locals.clone(),
        };
        let fields = block(&mut body, &mut locals);
        // view elements after aggregates, so that a view loaded inside a rewritten statement is seen
        let views = crate::kernel_view::resolve(&mut body, &self.views);
        let mut decls = locals.decls;
        // tile values after views. A malformed one is left in place for the checker to refuse.
        let (mut tiled, mut allocs) = (body.clone(), self.allocs.clone());
        let mut with_tiles = decls.clone();
        let tiles = matches!(
            crate::kernel_tile_value::lower(self, &mut tiled, &mut with_tiles, &mut allocs),
            Ok(true)
        );
        if tiles {
            body = tiled;
            decls = with_tiles;
        }
        if !fields && !views && !tiles {
            return Cow::Borrowed(self);
        }
        let mut out = self.clone();
        out.body = body;
        out.locals = decls;
        if tiles {
            out.allocs = allocs;
        }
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

/// The groups of the function being rewritten, and its locals, which gain the temporaries.
struct Locals<'a> {
    groups: &'a [LocalGroup],
    decls: Vec<LocalDecl>,
}

/// The fields of `e` when it is an aggregate, or a `Select` of two with as many fields each.
fn fields(e: &ScalarExpr) -> Option<Vec<ScalarExpr>> {
    match e {
        ScalarExpr::Aggregate(f) => Some(f.clone()),
        ScalarExpr::Select(c, a, b) => {
            let (a, b) = (fields(a)?, fields(b)?);
            (a.len() == b.len()).then(|| {
                a.into_iter()
                    .zip(b)
                    .map(|(a, b)| ScalarExpr::Select(c.clone(), Box::new(a), Box::new(b)))
                    .collect()
            })
        }
        _ => None,
    }
}

/// The scalar leaves of the aggregate `e`, in field order; `None` when `e` is not an aggregate.
fn leaves(e: &ScalarExpr) -> Option<Vec<ScalarExpr>> {
    let mut out = Vec::new();
    for f in fields(e)? {
        match leaves(&f) {
            Some(inner) => out.extend(inner),
            None => out.push(f),
        }
    }
    Some(out)
}

/// Whether `e` reads one of `locals`.
fn reads(e: &ScalarExpr, locals: &[u32]) -> bool {
    if let ScalarExpr::Local(l) = e {
        return locals.contains(l);
    }
    let mut found = false;
    let _ = map_children::<()>(e, &mut |c| {
        found |= reads(c, locals);
        Ok(c.clone())
    });
    found
}

/// The scalar statements for a `LetGroup` (`declare`) or an `AssignGroup`. When a leaf reads the group, every leaf goes
/// through a temporary first.
fn group_statements(
    locals: &mut Locals<'_>,
    group: u32,
    value: &ScalarExpr,
    declare: bool,
) -> Option<Vec<Stmt>> {
    let members = &locals.groups.get(group as usize)?.locals;
    let values = leaves(value)?;
    if values.len() != members.len() || members.is_empty() {
        return None;
    }
    let set = |local, value| match declare {
        true => Stmt::Let { local, init: value },
        false => Stmt::Assign { local, value },
    };
    if !values.iter().any(|v| reads(v, members)) {
        return Some(
            members
                .iter()
                .zip(values)
                .map(|(&l, v)| set(l, v))
                .collect(),
        );
    }
    let mut first = Vec::with_capacity(values.len());
    let mut then = Vec::with_capacity(values.len());
    for (&member, init) in members.iter().zip(values) {
        let decl = *locals.decls.get(member as usize)?;
        let temp = locals.decls.len() as u32;
        locals.decls.push(decl);
        first.push(Stmt::Let { local: temp, init });
        then.push(set(member, ScalarExpr::Local(temp)));
    }
    first.extend(then);
    Some(first)
}

/// The stores of a `StoreAggregate`.
fn store_statements(
    buffer: u32,
    byte_offset: &ScalarExpr,
    members: &[AggregateMember],
    value: &ScalarExpr,
) -> Option<Vec<Stmt>> {
    let values = leaves(value)?;
    if values.len() != members.len() || members.is_empty() {
        return None;
    }
    let stores = members.iter().zip(values).map(|(m, value)| {
        let at = ScalarExpr::ConstInt(i128::from(m.offset), ElementKind::U32);
        Stmt::Store {
            place: Place::Raw {
                buffer,
                byte_offset: ScalarExpr::Add(Box::new(byte_offset.clone()), Box::new(at)),
                elem: m.elem,
            },
            value,
        }
    });
    Some(stores.collect())
}

/// The loads of a `LoadGroup`: one `Load` per local of the group, each declaring it.
fn load_statements(
    locals: &Locals<'_>,
    group: u32,
    buffer: u32,
    byte_offset: &ScalarExpr,
    members: &[AggregateMember],
) -> Option<Vec<Stmt>> {
    let group = &locals.groups.get(group as usize)?.locals;
    if group.len() != members.len() || members.is_empty() {
        return None;
    }
    let loads = group.iter().zip(members).map(|(&local, m)| {
        let at = ScalarExpr::ConstInt(i128::from(m.offset), ElementKind::U32);
        Stmt::Load {
            local,
            place: Place::Raw {
                buffer,
                byte_offset: ScalarExpr::Add(Box::new(byte_offset.clone()), Box::new(at)),
                elem: m.elem,
            },
        }
    });
    Some(loads.collect())
}

/// What replaces a whole-aggregate statement; `None` for any other, and for a malformed one.
fn expand(st: &Stmt, locals: &mut Locals<'_>) -> Option<Vec<Stmt>> {
    match st {
        Stmt::LetGroup { group, value } => group_statements(locals, *group, value, true),
        Stmt::AssignGroup { group, value } => group_statements(locals, *group, value, false),
        Stmt::StoreAggregate {
            buffer,
            byte_offset,
            members,
            value,
        } => store_statements(*buffer, byte_offset, members, value),
        Stmt::LoadGroup {
            group,
            buffer,
            byte_offset,
            members,
        } => load_statements(locals, *group, *buffer, byte_offset, members),
        _ => crate::kernel_lanes::expand(st, &mut locals.decls),
    }
}

fn block(b: &mut Block, locals: &mut Locals<'_>) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(b.0.len());
    for mut st in std::mem::take(&mut b.0) {
        changed |= statement(&mut st, locals);
        match expand(&st, locals) {
            Some(mut scalar) => {
                changed = true;
                for s in &mut scalar {
                    statement(s, locals);
                }
                out.append(&mut scalar);
            }
            None => out.push(st),
        }
    }
    b.0 = out;
    changed
}

fn statement(st: &mut Stmt, locals: &mut Locals<'_>) -> bool {
    match st {
        Stmt::Let { init: e, .. }
        | Stmt::Assign { value: e, .. }
        | Stmt::Store { value: e, .. }
        | Stmt::MarkedStore { value: e, .. }
        | Stmt::AtomicStore { value: e, .. }
        | Stmt::StoreAsyncCluster { value: e, .. }
        | Stmt::MaskedStore { value: e, .. } => rewrite(e),
        Stmt::If {
            cond, then, els, ..
        } => rewrite(cond) | block(then, locals) | block(els, locals),
        Stmt::For { body, .. } | Stmt::While { body, .. } => block(body, locals),
        Stmt::LetGroup { value, .. } | Stmt::AssignGroup { value, .. } => rewrite(value),
        Stmt::StoreAggregate {
            byte_offset, value, ..
        } => rewrite(byte_offset) | rewrite(value),
        Stmt::LoadGroup { byte_offset, .. } => rewrite(byte_offset),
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
