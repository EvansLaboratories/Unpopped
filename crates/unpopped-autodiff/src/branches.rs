// SPDX-License-Identifier: MIT OR Apache-2.0
//! The forward sweep of reverse mode, which keeps what the reverse sweep reads. A local declared inside a branch goes
//! out of scope with it, so every such declaration is first moved to the top of the function.

use std::collections::BTreeSet;

use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, KernelFn, Stmt};
use unpopped_vocab::ElementKind;

use crate::floats::{constant_in, has_tangent};
use crate::reverse::{bound, defined, unsupported};
use crate::{AutodiffError, Tangents, add_local};

/// Zero, or false, as the first value of a local of type `elem`.
fn zero(compute: ElementKind, elem: ElementKind) -> E {
    if has_tangent(elem) {
        constant_in(compute, 0.0, elem)
    } else if elem == ElementKind::Bool {
        let n = || Box::new(E::ConstInt(0, ElementKind::U32));
        E::Binary(BinaryOp::CmpNe, n(), n())
    } else {
        E::ConstInt(0, elem)
    }
}

/// `k` with every local that a branch declares declared at the top instead, and assigned where it was declared.
pub(crate) fn hoist(mut k: KernelFn) -> Result<KernelFn, AutodiffError> {
    let mut moved = BTreeSet::new();
    for s in &k.body.0 {
        if let Stmt::If { then, els, .. } = s {
            declared(then, &mut moved);
            declared(els, &mut moved);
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
                "a vector or pointer local declared in a branch",
            ));
        }
        let init = zero(k.compute, decl.elem);
        body.push(Stmt::Let { local, init });
    }
    let original = std::mem::replace(&mut k.body, Block(Vec::new()));
    body.extend(assigning(original, &moved, &mut k).0);
    k.body = Block(body);
    Ok(k)
}

/// Every local declared in `block` or in a branch inside it.
fn declared(block: &Block, found: &mut BTreeSet<u32>) {
    for s in &block.0 {
        match s {
            Stmt::Let { .. } | Stmt::Load { .. } => found.extend(defined(s)),
            Stmt::If { then, els, .. } => {
                declared(then, found);
                declared(els, found);
            }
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
            other => out.push(other),
        }
    }
    Block(out)
}

/// What the reverse sweep undoes.
pub(crate) enum Step {
    /// A statement, and the local holding the value an assignment replaced.
    One(Box<Stmt>, Option<u32>),
    /// An `If`, and the local holding its condition.
    Branch {
        cond: u32,
        then: Vec<Step>,
        els: Vec<Step>,
    },
}

pub(crate) struct Forward<'a> {
    rules: &'a Tangents,
    out: &'a mut KernelFn,
    /// Declarations, at the top, of the values kept from inside a branch.
    kept: Vec<Stmt>,
}

impl<'a> Forward<'a> {
    /// The original statements, with a copy of each value that an assignment replaces and of each branch condition.
    pub(crate) fn run(
        k: &KernelFn,
        rules: &'a Tangents,
        out: &'a mut KernelFn,
    ) -> Result<(Vec<Stmt>, Vec<Step>), AutodiffError> {
        let mut sweep = Self {
            rules,
            out,
            kept: Vec::new(),
        };
        let (body, steps) = sweep.block(&k.body, false)?;
        let mut all = sweep.kept;
        all.extend(body.0);
        Ok((all, steps))
    }

    fn block(
        &mut self,
        block: &Block,
        in_branch: bool,
    ) -> Result<(Block, Vec<Step>), AutodiffError> {
        let mut body = Vec::new();
        let mut steps = Vec::new();
        for s in &block.0 {
            if let Stmt::If { cond, then, els } = s {
                steps.push(self.branch(cond, (then, els), in_branch, &mut body)?);
                continue;
            }
            let saved = match s {
                Stmt::Assign { local, .. } => {
                    let elem = self.out.locals[*local as usize].elem;
                    Some(self.keep(elem, E::Local(*local), in_branch, &mut body))
                }
                _ => None,
            };
            body.push(s.clone());
            steps.push(Step::One(Box::new(s.clone()), saved));
        }
        Ok((Block(body), steps))
    }

    fn branch(
        &mut self,
        cond: &E,
        (then, els): (&Block, &Block),
        in_branch: bool,
        body: &mut Vec<Stmt>,
    ) -> Result<Step, AutodiffError> {
        let elem = self.rules.ty_of(cond)?;
        let kept = self.keep(elem, cond.clone(), in_branch, body);
        let (then, then_steps) = self.block(then, true)?;
        let (els, els_steps) = self.block(els, true)?;
        body.push(Stmt::If {
            cond: E::Local(kept),
            then,
            els,
        });
        Ok(Step::Branch {
            cond: kept,
            then: then_steps,
            els: els_steps,
        })
    }

    /// A new local holding `value`, in scope for the rest of the kernel.
    fn keep(&mut self, elem: ElementKind, value: E, in_branch: bool, body: &mut Vec<Stmt>) -> u32 {
        if !in_branch {
            return bound(elem, value, self.out, body);
        }
        let local = add_local(self.out, elem);
        self.kept.push(Stmt::Let {
            local,
            init: zero(self.out.compute, elem),
        });
        body.push(Stmt::Assign { local, value });
        local
    }
}
