// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Break`, `Continue` and `Return` rewritten as flags, so that reverse mode sees only `If`, `For` and `While`.
//! A statement after one that may leave is put under `If` on the flag, so the sweeps undo exactly what ran.

use std::collections::BTreeSet;

use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, KernelFn, Stmt};
use unpopped_vocab::ElementKind;

use crate::add_local;
use crate::loops::word;

/// Rewrite every early exit of `k`, adding the flags to `flags`: locals that no statement but the ones added here
/// reads, so the forward sweep need not keep their old values.
pub(crate) fn lower(k: &mut KernelFn, flags: &mut BTreeSet<u32>) {
    let body = std::mem::replace(&mut k.body, Block(Vec::new()));
    let mut lowering = Lowering {
        k,
        flags,
        declarations: Vec::new(),
        returned: 0,
    };
    let mut top = Context::default();
    if returns(&body) {
        lowering.returned = lowering.flag();
        top.skip = Some(lowering.returned);
    }
    let body = lowering.block(&body.0, top);
    let mut all = lowering.declarations;
    all.extend(body);
    k.body = Block(all);
}

/// The flags of the loop, or of the function outside any loop.
#[derive(Clone, Copy, Default)]
struct Context {
    /// Set when the rest of the pass, or of the function, is not to run.
    skip: Option<u32>,
    /// Set when the loop is to make no more passes.
    broke: Option<u32>,
}

struct Lowering<'a> {
    k: &'a mut KernelFn,
    flags: &'a mut BTreeSet<u32>,
    declarations: Vec<Stmt>,
    /// The flag of `Return`, if the function has one.
    returned: u32,
}

impl Lowering<'_> {
    /// A new flag, a `u32` that is 0 or 1, declared clear at the start of the function.
    fn flag(&mut self) -> u32 {
        let local = add_local(self.k, ElementKind::U32);
        self.flags.insert(local);
        self.declarations.push(Stmt::Let {
            local,
            init: word(0),
        });
        local
    }

    fn block(&mut self, statements: &[Stmt], at: Context) -> Vec<Stmt> {
        let mut out = Vec::new();
        for (i, s) in statements.iter().enumerate() {
            let may_leave = self.statement(s, at, &mut out);
            let rest = &statements[i + 1..];
            // A checked kernel has nothing after a `Break`, `Continue` or `Return`, so a rest follows a flag test.
            if let (true, false, Some(skip)) = (may_leave, rest.is_empty(), at.skip) {
                let rest = self.block(rest, at);
                out.push(unless(skip, rest));
                break;
            }
        }
        out
    }

    /// Append `s` rewritten; say whether it may set the flags of `at`.
    fn statement(&mut self, s: &Stmt, at: Context, out: &mut Vec<Stmt>) -> bool {
        match s {
            Stmt::Break => out.extend([at.broke, at.skip].into_iter().flatten().map(raise)),
            Stmt::Continue => out.extend(at.skip.map(raise)),
            Stmt::Return => {
                out.push(raise(self.returned));
                let others = [at.broke, at.skip].into_iter().flatten();
                out.extend(others.filter(|&f| f != self.returned).map(raise));
            }
            Stmt::If { cond, then, els } => {
                let then = Block(self.block(&then.0, at));
                let els = Block(self.block(&els.0, at));
                out.push(Stmt::If {
                    cond: cond.clone(),
                    then,
                    els,
                });
                return leaves(s);
            }
            Stmt::For { body, .. } => {
                self.for_loop(s, body, out);
                return self.after_loop(body, at, out);
            }
            Stmt::While { cond, body } => {
                self.while_loop(cond, body, out);
                return self.after_loop(body, at, out);
            }
            other => {
                out.push(other.clone());
                return false;
            }
        }
        true
    }

    /// The flags a loop with this body needs, and the body rewritten to use them, `skip` cleared first.
    fn pass(&mut self, body: &Block) -> (Context, Vec<Stmt>) {
        let broke = (breaks(body) || returns(body)).then(|| self.flag());
        let skip = (broke.is_some() || continues(body)).then(|| self.flag());
        let at = Context { skip, broke };
        let mut pass: Vec<Stmt> = skip.map(lower_flag).into_iter().collect();
        pass.extend(self.block(&body.0, at));
        (at, pass)
    }

    /// A `For` that leaves early still counts through its range, doing nothing.
    fn for_loop(&mut self, s: &Stmt, body: &Block, out: &mut Vec<Stmt>) {
        let (at, mut pass) = self.pass(body);
        if let Some(broke) = at.broke {
            out.push(lower_flag(broke));
            pass = vec![unless(broke, pass)];
        }
        let mut s = s.clone();
        if let Stmt::For { body, .. } = &mut s {
            *body = Block(pass);
        }
        out.push(s);
    }

    /// A `While` that leaves early keeps its condition in a flag, evaluated where the original evaluates it.
    fn while_loop(&mut self, cond: &E, body: &Block, out: &mut Vec<Stmt>) {
        let (at, mut pass) = self.pass(body);
        let mut cond = cond.clone();
        if let Some(broke) = at.broke {
            let go = self.flag();
            let test = set_to(go, cond);
            out.extend([lower_flag(broke), test.clone()]);
            pass.push(Stmt::If {
                cond: E::Local(broke),
                then: Block(vec![lower_flag(go)]),
                els: Block(vec![test]),
            });
            cond = E::Local(go);
        }
        out.push(Stmt::While {
            cond,
            body: Block(pass),
        });
    }

    /// A `Return` inside a loop also leaves the loop around it.
    fn after_loop(&self, body: &Block, at: Context, out: &mut Vec<Stmt>) -> bool {
        if !returns(body) {
            return false;
        }
        let around: Vec<Stmt> = [at.broke, at.skip]
            .into_iter()
            .flatten()
            .filter(|&f| f != self.returned)
            .map(raise)
            .collect();
        if !around.is_empty() {
            out.push(Stmt::If {
                cond: E::Local(self.returned),
                then: Block(around),
                els: Block(Vec::new()),
            });
        }
        true
    }
}

fn raise(flag: u32) -> Stmt {
    Stmt::Assign {
        local: flag,
        value: word(1),
    }
}

fn lower_flag(flag: u32) -> Stmt {
    Stmt::Assign {
        local: flag,
        value: word(0),
    }
}

/// Set `flag` to whether `cond` holds.
fn set_to(flag: u32, cond: E) -> Stmt {
    Stmt::If {
        cond,
        then: Block(vec![raise(flag)]),
        els: Block(vec![lower_flag(flag)]),
    }
}

fn unless(flag: u32, statements: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: E::Local(flag),
        then: Block(Vec::new()),
        els: Block(statements),
    }
}

/// Whether `s` is, or holds outside any inner loop, an exit.
fn leaves(s: &Stmt) -> bool {
    match s {
        Stmt::Break | Stmt::Continue | Stmt::Return => true,
        Stmt::If { then, els, .. } => then.0.iter().chain(&els.0).any(leaves),
        Stmt::For { body, .. } | Stmt::While { body, .. } => returns(body),
        _ => false,
    }
}

fn any(block: &Block, into_loops: bool, found: &impl Fn(&Stmt) -> bool) -> bool {
    block.0.iter().any(|s| match s {
        Stmt::If { then, els, .. } => any(then, into_loops, found) || any(els, into_loops, found),
        Stmt::For { body, .. } | Stmt::While { body, .. } => {
            into_loops && any(body, into_loops, found)
        }
        other => found(other),
    })
}

fn returns(block: &Block) -> bool {
    any(block, true, &|s| matches!(s, Stmt::Return))
}

fn breaks(block: &Block) -> bool {
    any(block, false, &|s| matches!(s, Stmt::Break))
}

fn continues(block: &Block) -> bool {
    any(block, false, &|s| matches!(s, Stmt::Continue))
}
