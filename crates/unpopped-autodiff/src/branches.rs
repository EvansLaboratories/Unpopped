// SPDX-License-Identifier: MIT OR Apache-2.0
//! The forward sweep of reverse mode, which keeps what the reverse sweep reads. A local declared inside a branch or a
//! loop goes out of scope with it, so every such declaration is first moved to the top of the function. Outside a loop a
//! kept value is a local; inside one it is an element of a tape, one element for each pass.

use std::collections::BTreeSet;

use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, KernelFn, Place, Stmt};
use unpopped_vocab::ElementKind;

use crate::floats::{constant_in, has_tangent};
use crate::inline::Custom;
use crate::loops::{Kept, Loop, check_counters};
use crate::reverse::{bound, defined, unsupported};
use crate::{AutodiffError, Tangents, add_local};

/// Zero, or false, as the first value of a local of type `elem`.
fn zero(compute: ElementKind, elem: ElementKind) -> E {
    if has_tangent(elem) {
        constant_in(compute, 0.0, elem)
    } else {
        E::ConstInt(0, elem)
    }
}

/// `k` with every local that a branch or a loop declares declared at the top instead, and assigned where it was
/// declared.
pub(crate) fn hoist(mut k: KernelFn) -> Result<KernelFn, AutodiffError> {
    check_counters(&k.body)?;
    let mut moved = BTreeSet::new();
    for s in &k.body.0 {
        match s {
            Stmt::If { then, els, .. } => {
                declared(then, &mut moved);
                declared(els, &mut moved);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => declared(body, &mut moved),
            _ => {}
        }
    }
    if moved.is_empty() {
        return Ok(k);
    }
    let mut body = Vec::new();
    for &local in &moved {
        let decl = &k.locals[local as usize];
        if decl.lanes != 1 || decl.pointer.is_some() {
            return Err(unsupported(
                "a vector or pointer local declared in a branch or a loop",
            ));
        }
        // No expression of the IR is a constant `Bool`, so there is nothing to declare it with.
        if decl.elem == ElementKind::Bool {
            return Err(unsupported("a Bool local declared in a branch or a loop"));
        }
        let init = zero(k.compute, decl.elem);
        body.push(Stmt::Let { local, init });
    }
    let original = std::mem::replace(&mut k.body, Block(Vec::new()));
    body.extend(assigning(original, &moved, &mut k).0);
    k.body = Block(body);
    Ok(k)
}

/// Every local that a `Let` or a `Load` declares in `block` or in a branch or loop inside it.
fn declared(block: &Block, found: &mut BTreeSet<u32>) {
    for s in &block.0 {
        match s {
            Stmt::Let { .. } | Stmt::Load { .. } => found.extend(defined(s)),
            Stmt::If { then, els, .. } => {
                declared(then, found);
                declared(els, found);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => declared(body, found),
            _ => {}
        }
    }
}

/// `block` with each declaration of a local in `moved` turned into an assignment.
fn assigning(block: Block, moved: &BTreeSet<u32>, k: &mut KernelFn) -> Block {
    let mut out = Vec::new();
    for s in block.0 {
        match s {
            Stmt::Let { local, init } if moved.contains(&local) => {
                out.push(Stmt::Assign { local, value: init });
            }
            // A load declares its local, so it loads into a new one.
            Stmt::Load { local, place } if moved.contains(&local) => {
                let loaded = add_local(k, k.locals[local as usize].elem);
                out.push(Stmt::Load {
                    local: loaded,
                    place,
                });
                out.push(Stmt::Assign {
                    local,
                    value: E::Local(loaded),
                });
            }
            Stmt::If { cond, then, els } => out.push(Stmt::If {
                cond,
                then: assigning(then, moved, k),
                els: assigning(els, moved, k),
            }),
            Stmt::For {
                local,
                start,
                end,
                step,
                unroll,
                body,
            } => out.push(Stmt::For {
                local,
                start,
                end,
                step,
                unroll,
                body: assigning(body, moved, k),
            }),
            Stmt::While { cond, body } => out.push(Stmt::While {
                cond,
                body: assigning(body, moved, k),
            }),
            other => out.push(other),
        }
    }
    Block(out)
}

/// What the reverse sweep undoes.
pub(crate) enum Step {
    /// A statement, and the value an assignment replaced.
    One(Box<Stmt>, Option<Kept>),
    /// An `If`, and its condition.
    Branch {
        cond: Kept,
        then: Vec<Step>,
        els: Vec<Step>,
    },
    /// A `For` or a `While`.
    Loop(Box<Loop>),
    /// A call with a custom derivative.
    Custom(Box<Custom>),
}

/// Where the forward sweep is.
#[derive(Clone, Copy, Default)]
pub(crate) struct Nest {
    /// Inside a branch or a loop, so a new local goes out of scope before the reverse sweep.
    pub(crate) inner: bool,
    /// Inside a loop: the local counting the passes of the innermost one, and the most passes it can make.
    pub(crate) passes: Option<(u32, u32)>,
}

/// What the forward sweep is told.
pub(crate) struct Given<'a> {
    pub(crate) rules: &'a Tangents,
    /// What each `Call` in the function stands for.
    pub(crate) custom: &'a [Custom],
    /// Locals the reverse sweep never reads, whose old values are not kept.
    pub(crate) flags: &'a BTreeSet<u32>,
    /// The most passes one entry of a `While` may make, if the caller gave a bound.
    pub(crate) most_passes: Option<u32>,
    /// See [`crate::memory::zeroed_by_stores`].
    pub(crate) unzeroed: Vec<Option<(u32, ElementKind)>>,
}

pub(crate) struct Forward<'a> {
    rules: &'a Tangents,
    /// What each `Call` in the function stands for.
    custom: &'a [Custom],
    /// Locals the reverse sweep never reads, whose old values are not kept.
    flags: &'a BTreeSet<u32>,
    /// The most passes one entry of a `While` may make, if the caller gave a bound.
    pub(crate) most_passes: Option<u32>,
    unzeroed: Vec<Option<(u32, ElementKind)>>,
    pub(crate) out: &'a mut KernelFn,
    /// Declarations, at the top, of the values kept from inside a branch and of the pass counts of loops.
    pub(crate) kept: Vec<Stmt>,
}

impl<'a> Forward<'a> {
    /// The original statements, with a copy of each value that an assignment replaces, of each branch condition and of
    /// each loop counter.
    pub(crate) fn run(
        k: &KernelFn,
        given: Given<'a>,
        out: &'a mut KernelFn,
    ) -> Result<(Vec<Stmt>, Vec<Step>), AutodiffError> {
        let mut sweep = Self {
            rules: given.rules,
            custom: given.custom,
            flags: given.flags,
            most_passes: given.most_passes,
            unzeroed: given.unzeroed,
            out,
            kept: Vec::new(),
        };
        let (body, steps) = sweep.block(&k.body, Nest::default())?;
        let mut all = sweep.kept;
        all.extend(body.0);
        Ok((all, steps))
    }

    pub(crate) fn block(
        &mut self,
        block: &Block,
        nest: Nest,
    ) -> Result<(Block, Vec<Step>), AutodiffError> {
        let mut body = Vec::new();
        let mut steps = Vec::new();
        for s in &block.0 {
            if let Stmt::If { cond, then, els } = s {
                steps.push(self.branch(cond, (then, els), nest, &mut body)?);
                continue;
            }
            if let Stmt::For { .. } = s {
                steps.push(self.looped(s, nest, &mut body)?);
                continue;
            }
            if let Stmt::While { cond, body: inner } = s {
                steps.push(self.repeated((cond, inner), nest, &mut body)?);
                continue;
            }
            if let Stmt::Call { callee, .. } = s {
                let custom = &self.custom[*callee as usize];
                body.extend_from_slice(&custom.primal.0);
                steps.push(Step::Custom(Box::new(custom.clone())));
                continue;
            }
            let saved = match s {
                Stmt::Assign { local, .. } if !self.flags.contains(local) => {
                    let elem = self.out.locals[*local as usize].elem;
                    Some(self.keep(elem, E::Local(*local), nest, &mut body))
                }
                _ => None,
            };
            body.push(s.clone());
            body.extend(self.zeroing(s));
            steps.push(Step::One(Box::new(s.clone()), saved));
        }
        Ok((Block(body), steps))
    }

    /// The store that zeroes the adjoint of the element `s` writes, if nothing else makes it zero.
    fn zeroing(&self, s: &Stmt) -> Option<Stmt> {
        let Stmt::Store {
            place: Place::Alloc { alloc, index },
            ..
        } = s
        else {
            return None;
        };
        let (adjoint, elem) = self.unzeroed.get(*alloc as usize).copied().flatten()?;
        Some(Stmt::Store {
            place: Place::Alloc {
                alloc: adjoint,
                index: index.clone(),
            },
            value: self.rules.constant(0.0, elem),
        })
    }

    fn branch(
        &mut self,
        cond: &E,
        (then, els): (&Block, &Block),
        nest: Nest,
        body: &mut Vec<Stmt>,
    ) -> Result<Step, AutodiffError> {
        let elem = self.rules.ty_of(cond)?;
        // A tape is not a local, so in a loop the condition is bound first and then copied to the tape.
        let mut value = cond.clone();
        if nest.passes.is_some() {
            value = E::Local(bound(elem, value, self.out, body));
        }
        let kept = self.keep(elem, value.clone(), nest, body);
        let inner = Nest {
            inner: true,
            ..nest
        };
        let (then, then_steps) = self.block(then, inner)?;
        let (els, els_steps) = self.block(els, inner)?;
        body.push(Stmt::If {
            cond: match kept {
                Kept::Local(local) => E::Local(local),
                Kept::Tape { .. } => value,
            },
            then,
            els,
        });
        Ok(Step::Branch {
            cond: kept,
            then: then_steps,
            els: els_steps,
        })
    }

    /// Keep `value` for the reverse sweep.
    pub(crate) fn keep(
        &mut self,
        elem: ElementKind,
        value: E,
        nest: Nest,
        body: &mut Vec<Stmt>,
    ) -> Kept {
        if let Some((pass, most)) = nest.passes {
            return self.tape(elem, value, (pass, most), body);
        }
        if !nest.inner {
            return Kept::Local(bound(elem, value, self.out, body));
        }
        let local = self.top(elem, zero(self.out.compute, elem));
        body.push(Stmt::Assign { local, value });
        Kept::Local(local)
    }

    /// A new local declared at the top, so it is in scope for the whole kernel.
    pub(crate) fn top(&mut self, elem: ElementKind, init: E) -> u32 {
        let local = add_local(self.out, elem);
        self.kept.push(Stmt::Let { local, init });
        local
    }
}
