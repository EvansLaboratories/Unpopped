// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::ExternPure` (ROADMAP U11): a pure extern call used as a value. A pure declaration may be reordered,
//! duplicated or dropped by its own words, so each such node is **hoisted** into a [`Stmt::ExternCall`] on a fresh local
//! just before its statement, and the checker, the oracle and cpu-c then see only the statement form.
//!
//! v1 hoists from the value of a `Let`, `Assign`, `Store` or `MaskedStore` and from an `If` condition. A node anywhere else
//! (a loop condition or bound, an index, a mask) stays where it is and type inference refuses it.

use std::borrow::Cow;

use crate::ir::ScalarExpr;
use crate::kernel::{Block, KernelError, KernelFn, LocalDecl, Module, Stmt};
use crate::types::map_children;
use unpopped_vocab::ElementKind;

impl Module {
    /// This module with every hoistable [`ScalarExpr::ExternPure`] turned into a [`Stmt::ExternCall`] on a fresh local; a
    /// backend calls this before it reads the statements.
    ///
    /// # Errors
    ///
    /// [`KernelError::ExternUnsupported`] for a node whose declaration is missing, not pure, or not of one result of its type.
    pub fn hoist_extern_pure(&self) -> Result<Cow<'_, Self>, KernelError> {
        hoist_extern_pure(self)
    }
}

/// `m` with every hoistable `ExternPure` replaced; `m` itself when there is nothing to replace.
///
/// # Errors
///
/// [`KernelError::ExternUnsupported`] for a node whose declaration is missing, not pure, or not of one result of its type.
pub(crate) fn hoist_extern_pure(m: &Module) -> Result<Cow<'_, Module>, KernelError> {
    let aggregates = m
        .fns
        .iter()
        .any(|f| matches!(f.resolve_aggregates(), Cow::Owned(_)));
    if m.externs.is_empty() && !aggregates {
        return Ok(Cow::Borrowed(m));
    }
    let mut out = m.clone();
    for f in &mut out.fns {
        if let Cow::Owned(r) = f.resolve_aggregates() {
            *f = r;
        }
    }
    for f in &mut out.fns {
        let body = std::mem::take(&mut f.body);
        f.body = block(m, f, body)?;
    }
    Ok(Cow::Owned(out))
}

fn block(m: &Module, f: &mut KernelFn, b: Block) -> Result<Block, KernelError> {
    let mut out = Vec::with_capacity(b.0.len());
    for mut st in b.0 {
        match &mut st {
            Stmt::Let { init: value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Store { value, .. }
            | Stmt::MarkedStore { value, .. }
            | Stmt::AtomicStore { value, .. }
            | Stmt::StoreAsyncCluster { value, .. }
            | Stmt::MaskedStore { value, .. }
            | Stmt::If { cond: value, .. } => *value = expr(m, f, value, &mut out)?,
            _ => {}
        }
        match &mut st {
            Stmt::If { then, els, .. } => {
                *then = block(m, f, std::mem::take(then))?;
                *els = block(m, f, std::mem::take(els))?;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                *body = block(m, f, std::mem::take(body))?;
            }
            _ => {}
        }
        out.push(st);
    }
    Ok(Block(out))
}

fn expr(
    m: &Module,
    f: &mut KernelFn,
    e: &ScalarExpr,
    pre: &mut Vec<Stmt>,
) -> Result<ScalarExpr, KernelError> {
    let e = map_children(e, &mut |c| expr(m, f, c, pre))?;
    let ScalarExpr::ExternPure { decl, ty, args } = e else {
        return Ok(e);
    };
    check_use(m, decl, ty)?;
    let local = u32::try_from(f.locals.len()).map_err(|_| refuse("too many locals"))?;
    f.locals.push(LocalDecl::scalar(ty));
    pre.push(Stmt::ExternCall {
        decl,
        args,
        results: vec![local],
        places: vec![],
    });
    Ok(ScalarExpr::Local(local))
}

fn check_use(m: &Module, decl: u32, ty: ElementKind) -> Result<(), KernelError> {
    let Some(d) = m.externs.get(decl as usize) else {
        return Err(refuse("an ExternPure of a declaration the module has not"));
    };
    if !d.effects.pure {
        return Err(refuse("an ExternPure of a declaration that is not pure"));
    }
    if d.results != [ty] {
        return Err(refuse(
            "an ExternPure whose type is not the declaration's single result",
        ));
    }
    Ok(())
}

fn refuse(what: &'static str) -> KernelError {
    KernelError::ExternUnsupported { what }
}
