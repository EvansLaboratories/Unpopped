// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ScalarExpr::ExternPure` (ROADMAP U11): a pure extern call used as a value. A pure declaration may be reordered,
//! duplicated or dropped by its own words, so each such node is **hoisted** into a [`Stmt::ExternCall`] on a fresh local
//! just before its statement, and the checker, the oracle and cpu-c then see only the statement form. A `While`
//! condition is evaluated on every pass, so its calls move to the top of the body, followed by
//! `if cond {} else { break; }`; a `continue` comes back to them.
//!
//! It hoists from the value of a `Let`, `Assign`, `Store`, `MaskedStore` or atomic, from an `If` or `While` condition, from
//! the bounds of a `For`, and from the addresses, masks and fills of the memory statements ([`address_exprs`]). A node
//! anywhere else (a tile or tensor-map coordinate, say) stays where it is and type inference refuses it.

use std::borrow::Cow;

use crate::ir::ScalarExpr;
use crate::kernel::{Block, KernelError, KernelFn, LocalDecl, Module, Place, Stmt};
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

/// The expressions of the addresses, masks and fills of a memory statement, and the operands of an atomic. One body for
/// the shared and the exclusive borrow, so the rewrite and the effects analysis cannot disagree about where to look.
macro_rules! address_exprs {
    ($name:ident, $place:ident, $($m:tt)?) => {
        fn $place(p: &$($m)? Place) -> Vec<&$($m)? ScalarExpr> {
            match p {
                Place::Logical { coords, .. } | Place::Multicast { coords, .. } => {
                    coords.into_iter().collect()
                }
                Place::Peer { device, coords, .. } => {
                    std::iter::once(device).chain(coords).collect()
                }
                Place::Alloc { index, .. } | Place::View { index, .. } | Place::Tile { index, .. } => {
                    vec![index]
                }
                Place::Raw { byte_offset, .. } | Place::AllocRaw { byte_offset, .. } => {
                    vec![byte_offset]
                }
                Place::Ptr { offset, .. } => vec![offset],
                Place::PtrBytes { byte_offset, .. } => vec![byte_offset],
                Place::ClusterPeer { block, index, .. } => vec![block, index],
            }
        }

        /// The address, mask, fill and atomic-operand expressions of `st`; none for a statement that has none.
        pub(crate) fn $name(st: &$($m)? Stmt) -> Vec<&$($m)? ScalarExpr> {
            match st {
                Stmt::Load { place, .. }
                | Stmt::Store { place, .. }
                | Stmt::MarkedLoad { place, .. }
                | Stmt::MarkedStore { place, .. }
                | Stmt::AtomicLoad { place, .. }
                | Stmt::AtomicStore { place, .. }
                | Stmt::MulticastLoadReduce { place, .. } => $place(place),
                Stmt::MaskedLoad { place, mask, fill, .. }
                | Stmt::MarkedMaskedLoad { place, mask, fill, .. } => {
                    let mut out = $place(place);
                    out.extend([mask, fill]);
                    out
                }
                Stmt::MaskedStore { place, mask, .. } => {
                    let mut out = $place(place);
                    out.push(mask);
                    out
                }
                Stmt::AtomicRmw { place, value, .. } | Stmt::AtomicRmwL2 { place, value, .. } => {
                    let mut out = $place(place);
                    out.push(value);
                    out
                }
                Stmt::AtomicCas { place, expected, desired, .. }
                | Stmt::AtomicCasWeak { place, expected, desired, .. } => {
                    let mut out = $place(place);
                    out.extend([expected, desired]);
                    out
                }
                Stmt::StorePtr { index, .. } => vec![index],
                Stmt::LoadLanes { stride, .. } | Stmt::StoreLanes { stride, .. } => vec![stride],
                Stmt::StoreAggregate { byte_offset, .. } | Stmt::LoadGroup { byte_offset, .. } => {
                    vec![byte_offset]
                }
                _ => Vec::new(),
            }
        }
    };
}

address_exprs!(address_exprs, place_exprs,);
address_exprs!(address_exprs_mut, place_exprs_mut, mut);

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
            // evaluated once, before the first pass, in this order
            Stmt::For {
                start, end, step, ..
            } => {
                for bound in [start, end, step] {
                    *bound = expr(m, f, bound, &mut out)?;
                }
            }
            _ => {}
        }
        for e in address_exprs_mut(&mut st) {
            *e = expr(m, f, e, &mut out)?;
        }
        match &mut st {
            Stmt::If { then, els, .. } => {
                *then = block(m, f, std::mem::take(then))?;
                *els = block(m, f, std::mem::take(els))?;
            }
            Stmt::For { body, .. } => *body = block(m, f, std::mem::take(body))?,
            Stmt::While { cond, body } => {
                *body = block(m, f, std::mem::take(body))?;
                while_cond(m, f, cond, body)?;
            }
            _ => {}
        }
        out.push(st);
    }
    Ok(Block(out))
}

/// The calls of a `While` condition, made on every pass: they go to the top of `body` with the test behind them,
/// and the loop's own condition becomes true.
fn while_cond(
    m: &Module,
    f: &mut KernelFn,
    cond: &mut ScalarExpr,
    body: &mut Block,
) -> Result<(), KernelError> {
    let mut pre = Vec::new();
    let test = expr(m, f, cond, &mut pre)?;
    if pre.is_empty() {
        return Ok(());
    }
    pre.push(Stmt::If {
        cond: test,
        then: Block(vec![]),
        els: Block(vec![Stmt::Break]),
    });
    pre.append(&mut body.0);
    body.0 = pre;
    *cond = ScalarExpr::ConstInt(1, ElementKind::I32);
    Ok(())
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
