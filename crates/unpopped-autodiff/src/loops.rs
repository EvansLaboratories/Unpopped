// SPDX-License-Identifier: MIT OR Apache-2.0
//! `For` and `While` in reverse mode. The forward sweep numbers the passes of each loop as they run and writes what a
//! pass keeps, a `For`'s counter included, to that element of a tape. The reverse loop makes as many passes, counting
//! the number back down. A `While` also keeps how many passes it made each time it was reached.

use std::collections::BTreeSet;

use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, KernelFn, Place, Stmt, Unroll};
use unpopped_vocab::ElementKind;

use crate::branches::{Forward, Nest, Step};
use crate::reverse::{defined, unsupported};
use crate::{AutodiffError, add_local};

/// The most passes the loops of one nest may make together, which is the length of a tape.
const MOST_PASSES: u32 = 1 << 16;

/// A value the forward sweep kept.
#[derive(Clone, Copy)]
pub(crate) enum Kept {
    Local(u32),
    /// The element of allocation `alloc` at the pass number held by local `pass`.
    Tape {
        alloc: u32,
        pass: u32,
        elem: ElementKind,
    },
}

impl Kept {
    /// A local holding the value, loading it from its tape first if it is on one.
    pub(crate) fn fetch(self, out: &mut KernelFn, body: &mut Vec<Stmt>) -> u32 {
        match self {
            Self::Local(local) => local,
            Self::Tape { alloc, pass, elem } => {
                let local = add_local(out, elem);
                body.push(Stmt::Load {
                    local,
                    place: element(alloc, pass),
                });
                local
            }
        }
    }
}

/// How many passes a loop made each time it was reached.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// A `For`: its bounds say.
    Fixed(u32),
    /// A `While`: the forward sweep counted.
    Made(Kept),
}

/// What the reverse sweep needs to undo a loop.
pub(crate) struct Loop {
    /// The local that numbers its passes.
    pub(crate) pass: u32,
    pub(crate) count: Count,
    /// The counter of a `For`, and the counter's value on each pass.
    pub(crate) counter: Option<(u32, Kept)>,
    pub(crate) body: Vec<Step>,
}

fn element(alloc: u32, pass: u32) -> Place {
    Place::Alloc {
        alloc,
        index: E::Local(pass),
    }
}

pub(crate) fn word(value: u32) -> E {
    E::ConstInt(i128::from(value), ElementKind::U32)
}

/// How many passes a loop with these bounds makes.
fn trips(start: &E, end: &E, step: &E) -> Result<u32, AutodiffError> {
    let (E::ConstInt(start, _), E::ConstInt(end, _), E::ConstInt(step, _)) = (start, end, step)
    else {
        return Err(unsupported(
            "reverse mode of a For whose bounds are not integer constants",
        ));
    };
    if *step == 0 {
        return Err(unsupported("reverse mode of a For with a zero step"));
    }
    let span = if *step > 0 {
        end.saturating_sub(*start)
    } else {
        start.saturating_sub(*end)
    };
    let span = u128::try_from(span).unwrap_or(0);
    u32::try_from(span.div_ceil(step.unsigned_abs())).map_err(|_| too_long())
}

fn too_long() -> AutodiffError {
    unsupported(format!(
        "reverse mode of loops that make more than {MOST_PASSES} passes"
    ))
}

/// Refuse a loop counter that another statement also declares: the reverse loop declares it again, where the other
/// declaration may still be in scope.
pub(crate) fn check_counters(body: &Block) -> Result<(), AutodiffError> {
    let mut counters = BTreeSet::new();
    let mut others = BTreeSet::new();
    declarations(body, &mut counters, &mut others);
    if counters.is_disjoint(&others) {
        Ok(())
    } else {
        Err(unsupported(
            "reverse mode of a loop counter that is also declared by another statement",
        ))
    }
}

fn declarations(block: &Block, counters: &mut BTreeSet<u32>, others: &mut BTreeSet<u32>) {
    for s in &block.0 {
        match s {
            Stmt::Let { .. } | Stmt::Load { .. } => others.extend(defined(s)),
            Stmt::If { then, els, .. } => {
                declarations(then, counters, others);
                declarations(els, counters, others);
            }
            Stmt::For { local, body, .. } => {
                counters.insert(*local);
                declarations(body, counters, others);
            }
            Stmt::While { body, .. } => declarations(body, counters, others),
            _ => {}
        }
    }
}

impl Forward<'_> {
    /// An element of a new tape, set to `value`.
    pub(crate) fn tape(
        &mut self,
        elem: ElementKind,
        value: E,
        (pass, most): (u32, u32),
        body: &mut Vec<Stmt>,
    ) -> Kept {
        let alloc = self.out.allocs.len() as u32;
        self.out.allocs.push(AllocDecl::new(
            format!("tape{alloc}"),
            MemorySpace::Private,
            elem,
            // An allocation cannot be empty, even for a loop that makes no pass.
            Extent::Static(most.max(1)),
        ));
        body.push(Stmt::Store {
            place: element(alloc, pass),
            value,
        });
        Kept::Tape { alloc, pass, elem }
    }

    /// The loop, keeping its counter and numbering its passes.
    pub(crate) fn looped(
        &mut self,
        s: &Stmt,
        nest: Nest,
        body: &mut Vec<Stmt>,
    ) -> Result<Step, AutodiffError> {
        let Stmt::For {
            local,
            start,
            end,
            step,
            unroll,
            body: inner,
        } = s
        else {
            return Err(unsupported("reverse mode of this loop"));
        };
        let trips = trips(start, end, step)?;
        let most = passes_in_all(nest, trips)?;
        let pass = self.top(ElementKind::U32, word(0));
        let inside = Nest {
            inner: true,
            passes: Some((pass, most)),
        };
        let mut pass_body = Vec::new();
        let elem = self.out.locals[*local as usize].elem;
        let kept = self.keep(elem, E::Local(*local), inside, &mut pass_body);
        let (forward, steps) = self.block(inner, inside)?;
        pass_body.extend(forward.0);
        pass_body.push(next(pass));
        body.push(Stmt::For {
            local: *local,
            start: start.clone(),
            end: end.clone(),
            step: step.clone(),
            unroll: *unroll,
            body: Block(pass_body),
        });
        Ok(Step::Loop(Box::new(Loop {
            pass,
            count: Count::Fixed(trips),
            counter: Some((*local, kept)),
            body: steps,
        })))
    }

    /// The `While`, trapping past the caller's bound, numbering its passes and keeping how many it made.
    pub(crate) fn repeated(
        &mut self,
        (cond, inner): (&E, &Block),
        nest: Nest,
        body: &mut Vec<Stmt>,
    ) -> Result<Step, AutodiffError> {
        let Some(bound) = self.most_passes else {
            return Err(unsupported(
                "reverse mode of a While without a bound on its passes (`reverse_bounded` takes one)",
            ));
        };
        let most = passes_in_all(nest, bound)?;
        let pass = self.top(ElementKind::U32, word(0));
        let made = self.top(ElementKind::U32, word(0));
        body.push(Stmt::Assign {
            local: made,
            value: word(0),
        });
        let inside = Nest {
            inner: true,
            passes: Some((pass, most)),
        };
        let (forward, steps) = self.block(inner, inside)?;
        let mut pass_body = vec![trap_at(made, bound)];
        pass_body.extend(forward.0);
        pass_body.extend([next(pass), next(made)]);
        body.push(Stmt::While {
            cond: cond.clone(),
            body: Block(pass_body),
        });
        let made = self.keep(ElementKind::U32, E::Local(made), nest, body);
        Ok(Step::Loop(Box::new(Loop {
            pass,
            count: Count::Made(made),
            counter: None,
            body: steps,
        })))
    }
}

/// Add one to the `u32` local `local`.
fn next(local: u32) -> Stmt {
    Stmt::Assign {
        local,
        value: E::Add(Box::new(E::Local(local)), Box::new(word(1))),
    }
}

/// Trap if `made` passes have already run and another is starting.
fn trap_at(made: u32, bound: u32) -> Stmt {
    let full = E::Binary(
        BinaryOp::CmpGe,
        Box::new(E::Local(made)),
        Box::new(word(bound)),
    );
    Stmt::If {
        cond: full,
        then: Block(vec![Stmt::Trap]),
        els: Block(Vec::new()),
    }
}

/// The most passes a loop of `trips` passes makes, counted over every pass of the loops around it.
fn passes_in_all(nest: Nest, trips: u32) -> Result<u32, AutodiffError> {
    let outer = nest.passes.map_or(1, |(_, most)| most);
    outer
        .checked_mul(trips)
        .filter(|&n| n <= MOST_PASSES)
        .ok_or_else(too_long)
}

/// The reverse loop: each pass steps the pass number back, puts a `For`'s counter back, and runs `undo`.
pub(crate) fn backwards(lp: &Loop, undo: Vec<Stmt>, out: &mut KernelFn, body: &mut Vec<Stmt>) {
    let mut pass_body = vec![Stmt::Assign {
        local: lp.pass,
        value: E::Sub(Box::new(E::Local(lp.pass)), Box::new(word(1))),
    }];
    if let Some((counter, Kept::Tape { alloc, pass, .. })) = lp.counter {
        pass_body.push(Stmt::Load {
            local: counter,
            place: element(alloc, pass),
        });
    }
    pass_body.extend(undo);
    let end = match lp.count {
        Count::Fixed(trips) => word(trips),
        Count::Made(made) => E::Local(made.fetch(out, body)),
    };
    body.push(Stmt::For {
        local: add_local(out, ElementKind::U32),
        start: word(0),
        end,
        step: word(1),
        unroll: Unroll::default(),
        body: Block(pass_body),
    });
}
