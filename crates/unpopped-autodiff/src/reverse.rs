// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode: the original statements run first, then their adjoints, last one first. An `If` is reversed by an `If`
//! on the value its condition had, and a `For` or a `While` by a loop that goes through its passes from the last to the
//! first. Early exits are rewritten as flags before either sweep.
//!
//! A local that is assigned again keeps its earlier value in a copy, and the reverse sweep puts it back when it passes
//! that assignment, so every adjoint reads the values its statement read. The partial derivatives come from the forward
//! rules, with the tangent of one local set to one, so the two modes share every formula.

use crate::reverse_lanes::Taken;
use std::collections::BTreeSet;

use unpopped::exec::{MemorySpace, Scope};
use unpopped::ir::{ReduceOp, ScalarExpr as E};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, ParamKind, Place,
    Stmt, check_kernel,
};
use unpopped_vocab::ElementKind;

use crate::branches::{Forward, Given, Step, hoist};
use crate::exits;
use crate::floats::{has_tangent, rounded};
use crate::inline::Custom;
use crate::loops::{Kept, backwards};
use crate::memory::{declare_adjoints, zeroed_by_stores};
use crate::{AutodiffError, Tangents, add_local, check_types, local_ty, variant_name};

/// The kernel that computes `kernel` and then the gradient with respect to the parameters `wrt` (indices into
/// `kernel.params`), for a kernel whose threads run `Let`, `Assign`, `Load`, `Store`, `If` and `For` with integer
/// constants as its bounds.
///
/// The kernel may read and write `Private`, `Shared` and `Global` allocations, and read `Constant` ones. Each float one
/// gets an adjoint allocation of its own in the same memory; a `Private` one must have a fixed size and no layout.
/// Atomics are refused, and barriers are admitted only in the shape `phases` describes, so in a kernel with no
/// data race one thread uses each element of a `Shared` or `Global` allocation, or the barriers order the threads that
/// use it.
///
/// A kernel with a loop gets `Private` allocations that hold what each pass keeps. The oracle runs a kernel with
/// allocations only under `run_launch`, so it needs a one-thread launch there.
///
/// Parameter `kernel.params.len() + i` of the result belongs to parameter `wrt[i]`:
///
/// - for a buffer, a read-write adjoint buffer of the same type and rank. For an output the caller puts the seed there,
///   and the kernel leaves zero in each element it stores. For an input the gradient is added to what is there.
/// - for a float scalar, a write-only one-element buffer that receives the gradient.
///
/// In a launched kernel many threads may read one input element or the same scalar, so every gradient is added with a
/// relaxed atomic add (as is every addition to the adjoint of a `Shared` or `Global` allocation across a barrier): the
/// order of the additions is unspecified, a float scalar's buffer is read-write and its
/// gradient is added to what is there, and a gradient that is `F16` or `Bf16` is refused.
///
/// Each adjoint buffer must be distinct storage from every other argument.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated.
pub fn reverse(kernel: &KernelFn, wrt: &[usize]) -> Result<KernelFn, AutodiffError> {
    check_kernel(kernel).map_err(AutodiffError::Invalid)?;
    lowered(kernel, wrt, None)
}

/// [`reverse`] of a kernel that may also hold `While`, whose condition and body may read anything the other statements
/// may. Each time a `While` is reached it may make at most `most_passes` passes: the produced kernel traps before the
/// next one. The bound sizes the allocations that hold what each pass keeps.
///
/// # Errors
///
/// As [`reverse`]; the passes of one nest of loops, a `While` counting as `most_passes`, may be at most 65536.
pub fn reverse_bounded(
    kernel: &KernelFn,
    wrt: &[usize],
    most_passes: u32,
) -> Result<KernelFn, AutodiffError> {
    check_kernel(kernel).map_err(AutodiffError::Invalid)?;
    lowered(kernel, wrt, Some(most_passes))
}

fn lowered(
    kernel: &KernelFn,
    wrt: &[usize],
    most_passes: Option<u32>,
) -> Result<KernelFn, AutodiffError> {
    let mut source = kernel.resolve_aggregates().into_owned();
    let mut flags = BTreeSet::new();
    exits::lower(&mut source, &mut flags);
    transform(source, wrt, (&[], &flags, most_passes))
}

/// [`reverse`] of a function whose early exits are already rewritten, and in which `Call { callee: i }` stands for
/// `custom[i]`: the only calls it can hold, since a checked kernel has none. `flags` are the locals of the rewrite.
pub(crate) fn transform(
    source: KernelFn,
    wrt: &[usize],
    (custom, flags, most_passes): (&[Custom], &BTreeSet<u32>, Option<u32>),
) -> Result<KernelFn, AutodiffError> {
    check_supported(&source, wrt)?;
    let source = hoist(source)?;
    let mut out = source.clone();
    let mut sweep = Reverse::declare(&source, wrt, &mut out)?;
    let given = Given {
        rules: &sweep.rules,
        custom,
        flags,
        most_passes,
        unzeroed: zeroed_by_stores(&source, &sweep.allocs),
    };
    let (mut body, steps) = Forward::run(&source, given, &mut out)?;
    sweep.start(&mut out, &mut body);
    sweep.steps(&steps, &mut out, &mut body)?;
    sweep.scalar_gradients(&mut body);
    out.body = Block(body);
    out.name = format!("{}_rev", source.name);
    check_kernel(&out).map_err(AutodiffError::Invalid)?;
    Ok(out)
}

pub(crate) fn unsupported(what: impl Into<String>) -> AutodiffError {
    AutodiffError::Unsupported(what.into())
}

fn check_supported(k: &KernelFn, wrt: &[usize]) -> Result<(), AutodiffError> {
    if !matches!(k.compute, ElementKind::F32 | ElementKind::F64) {
        return Err(AutodiffError::ComputeType(k.compute));
    }
    if k.all_results().next().is_some() {
        return Err(unsupported("a function with a result"));
    }
    check_types(k, wrt)?;
    let mut defs = vec![0; k.locals.len()];
    count_definitions(&k.body, &mut defs);
    check_block(&k.body, true, &defs)?;
    check_collectives(k)?;
    crate::phases::check(k)
}

/// How many statements give each local a value.
fn count_definitions(block: &Block, defs: &mut [u32]) {
    for s in &block.0 {
        match s {
            Stmt::Let { local, .. }
            | Stmt::Assign { local, .. }
            | Stmt::Load { local, .. }
            | Stmt::Collective { result: local, .. } => defs[*local as usize] += 1,
            Stmt::If { then, els, .. } => {
                count_definitions(then, defs);
                count_definitions(els, defs);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => count_definitions(body, defs),
            _ => {}
        }
    }
}

/// A top-level collective is admitted in a kernel with no float `Shared` or `Global` allocation (a collective is a
/// rendezvous, and what it orders between threads is not modelled by reverse mode).
fn check_collectives(k: &KernelFn) -> Result<(), AutodiffError> {
    if !k
        .body
        .0
        .iter()
        .any(|s| matches!(s, Stmt::Collective { .. }))
    {
        return Ok(());
    }
    let shared = k.allocs.iter().find(|a| {
        matches!(a.space, MemorySpace::Shared | MemorySpace::Global) && !crate::is_integer(a.elem)
    });
    match shared {
        Some(a) => Err(unsupported(format!(
            "reverse mode of a collective in a kernel with the float allocation `{}` in shared or global memory",
            a.name
        ))),
        None => Ok(()),
    }
}

/// `top`: the statements of the kernel's own body, where a barrier or a collective is admitted (see `phases`). `defs`: how
/// many statements give each local a value.
fn check_block(block: &Block, top: bool, defs: &[u32]) -> Result<(), AutodiffError> {
    for s in &block.0 {
        match s {
            Stmt::Barrier { .. } if top => {}
            Stmt::Collective {
                kind,
                result,
                scope,
                ..
            } => check_one_collective(kind, (*result, *scope), top, defs)?,
            Stmt::Let { .. } | Stmt::Assign { .. } | Stmt::Call { .. } | Stmt::Trap => {}
            Stmt::Load {
                place: Place::Logical { .. } | Place::Alloc { .. },
                ..
            }
            | Stmt::Store {
                place: Place::Logical { .. } | Place::Alloc { .. },
                ..
            } => {}
            Stmt::If { then, els, .. } => {
                check_block(then, false, defs)?;
                check_block(els, false, defs)?;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => check_block(body, false, defs)?,
            other => {
                let what = format!("reverse mode of this {} statement", variant_name(other));
                return Err(unsupported(what));
            }
        }
    }
    Ok(())
}

/// A collective reverse mode admits: a top-level sum reduction, sum scan, broadcast or block shuffle whose result local is
/// assigned once.
fn check_one_collective(
    kind: &CollectiveKind,
    (result, scope): (u32, Scope),
    top: bool,
    defs: &[u32],
) -> Result<(), AutodiffError> {
    let moves = matches!(
        kind,
        CollectiveKind::Broadcast { .. } | CollectiveKind::Shuffle { .. }
    );
    let sums = matches!(
        kind,
        CollectiveKind::Reduce(ReduceOp::Sum)
            | CollectiveKind::Scan {
                op: ReduceOp::Sum,
                ..
            }
    );
    if !(top && (moves || sums)) {
        let place = if top { "" } else { " inside control flow" };
        return Err(unsupported(format!(
            "reverse mode of the collective {kind:?}{place}"
        )));
    }
    if defs[result as usize] != 1 {
        return Err(unsupported(
            "reverse mode of a collective whose result local is assigned more than once",
        ));
    }
    if moves {
        crate::reverse_lanes::check(kind, scope)?;
    }
    Ok(())
}

/// The local a statement gives a value.
pub(crate) fn defined(s: &Stmt) -> Option<u32> {
    match s {
        Stmt::Let { local, .. } | Stmt::Assign { local, .. } | Stmt::Load { local, .. } => {
            Some(*local)
        }
        _ => None,
    }
}

/// A collective over the adjoints `taken` of the lanes' results, its result in a new local.
fn adjoint_collective(
    kind: CollectiveKind,
    (taken, elem): (u32, ElementKind),
    scope: Scope,
    (out, body): (&mut KernelFn, &mut Vec<Stmt>),
) -> u32 {
    let into = add_local(out, elem);
    body.push(Stmt::Collective {
        kind,
        value: E::Local(taken),
        result: into,
        scope,
    });
    into
}

/// The adjoint of a sum scan: the total of the adjoints minus their shifted prefix.
fn scan_adjoint(
    exclusive: bool,
    taken: (u32, ElementKind),
    scope: Scope,
    (out, body): (&mut KernelFn, &mut Vec<Stmt>),
) -> u32 {
    let total = CollectiveKind::Reduce(ReduceOp::Sum);
    let total = adjoint_collective(total, taken, scope, (out, &mut *body));
    let shifted = CollectiveKind::Scan {
        op: ReduceOp::Sum,
        exclusive: !exclusive,
    };
    let shifted = adjoint_collective(shifted, taken, scope, (out, &mut *body));
    let difference = E::Sub(Box::new(E::Local(total)), Box::new(E::Local(shifted)));
    bound(taken.1, difference, out, body)
}

/// A new local of type `elem`, set to `init`.
pub(crate) fn bound(elem: ElementKind, init: E, out: &mut KernelFn, body: &mut Vec<Stmt>) -> u32 {
    let local = add_local(out, elem);
    body.push(Stmt::Let { local, init });
    local
}

struct Reverse {
    /// The forward rules. Its tangent map is empty except while one partial derivative is being taken.
    rules: Tangents,
    decls: Vec<LocalDecl>,
    /// Adjoint local of each original float local.
    adjoints: Vec<Option<u32>>,
    /// Adjoint buffer parameter of each original buffer parameter in `wrt`.
    buffers: Vec<Option<u32>>,
    /// Adjoint allocation of each original allocation.
    allocs: Vec<Option<u32>>,
    /// For each scalar parameter in `wrt`: its gradient buffer and its local.
    scalars: Vec<(u32, u32)>,
    /// A local holding one, for each float type in use.
    ones: Vec<(ElementKind, u32)>,
    /// Whether several threads may add to one gradient element.
    shared: bool,
    /// Whether the kernel has barriers, so that several threads may add to one element of a `Shared` or `Global`
    /// allocation's adjoint too.
    phased: bool,
}

impl Reverse {
    fn declare(k: &KernelFn, wrt: &[usize], out: &mut KernelFn) -> Result<Self, AutodiffError> {
        let mut sweep = Self {
            rules: Tangents {
                compute: k.compute,
                tys: k.locals.iter().map(local_ty).collect(),
                locals: vec![None; k.locals.len()],
                buffers: Vec::new(),
                elems: Vec::new(),
                allocs: Vec::new(),
            },
            decls: k.locals.clone(),
            adjoints: vec![None; k.locals.len()],
            buffers: vec![None; k.params.len()],
            allocs: declare_adjoints(k, out)?,
            scalars: Vec::new(),
            ones: Vec::new(),
            shared: k.launch.is_some(),
            phased: k.body.0.iter().any(|s| matches!(s, Stmt::Barrier { .. })),
        };
        for (i, &p) in wrt.iter().enumerate() {
            if wrt[..i].contains(&p) {
                return Err(AutodiffError::Parameter(p));
            }
            sweep.adjoint_param(k, p, out)?;
        }
        Ok(sweep)
    }

    fn adjoint_param(
        &mut self,
        k: &KernelFn,
        p: usize,
        out: &mut KernelFn,
    ) -> Result<(), AutodiffError> {
        let Some(param) = k.params.get(p) else {
            return Err(AutodiffError::Parameter(p));
        };
        let name = format!("d_{}", param.name);
        let index = out.params.len() as u32;
        match &param.kind {
            ParamKind::Buffer { elem, role, rank } if has_tangent(*elem) => {
                if *role == BufferRole::ReadWrite {
                    return Err(unsupported("reverse mode of a read-write float buffer"));
                }
                if *role == BufferRole::Read {
                    self.check_shared_sum(*elem)?;
                }
                self.buffers[p] = Some(index);
                out.params
                    .push(Param::buffer(name, *elem, BufferRole::ReadWrite, *rank));
            }
            ParamKind::Scalar { ty, local } if has_tangent(*ty) => {
                self.check_shared_sum(*ty)?;
                self.scalars.push((index, *local));
                let role = if self.shared {
                    BufferRole::ReadWrite
                } else {
                    BufferRole::Write
                };
                out.params.push(Param::buffer(name, *ty, role, Some(1)));
            }
            _ => return Err(AutodiffError::Parameter(p)),
        }
        Ok(())
    }

    /// Refuse a gradient several threads would add to that has no atomic add.
    fn check_shared_sum(&self, elem: ElementKind) -> Result<(), AutodiffError> {
        if self.shared && !matches!(elem, ElementKind::F32 | ElementKind::F64) {
            let what = format!("reverse mode of a {elem:?} input of a launched kernel");
            return Err(unsupported(what));
        }
        Ok(())
    }

    /// Set every adjoint to zero.
    fn start(&mut self, out: &mut KernelFn, body: &mut Vec<Stmt>) {
        for i in 0..self.decls.len() {
            let elem = self.decls[i].elem;
            if !has_tangent(elem) {
                continue;
            }
            if !self.ones.iter().any(|(k, _)| *k == elem) {
                let one = bound(elem, self.rules.constant(1.0, elem), out, body);
                self.ones.push((elem, one));
            }
            let zero = self.rules.constant(0.0, elem);
            self.adjoints[i] = Some(bound(elem, zero, out, body));
        }
    }

    /// The adjoints of `steps`, last one first.
    fn steps(
        &mut self,
        steps: &[Step],
        out: &mut KernelFn,
        body: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        for step in steps.iter().rev() {
            match step {
                Step::One(s, saved) => self.statement(s, *saved, out, body)?,
                Step::Custom(custom) => self.custom(custom, body),
                Step::Loop(lp) => {
                    let mut undo = Vec::new();
                    self.steps(&lp.body, out, &mut undo)?;
                    backwards(lp, undo, out, body);
                }
                Step::Branch { cond, then, els } => {
                    let cond = cond.fetch(out, body);
                    let mut taken = Vec::new();
                    self.steps(then, out, &mut taken)?;
                    let mut other = Vec::new();
                    self.steps(els, out, &mut other)?;
                    body.push(Stmt::If {
                        cond: E::Local(cond),
                        then: Block(taken),
                        els: Block(other),
                    });
                }
            }
        }
        Ok(())
    }

    /// The adjoint of a call with a custom derivative: take the adjoints of its values as the seeds, run the
    /// derivative, and add what it returns to the adjoints of the arguments.
    fn custom(&self, custom: &Custom, body: &mut Vec<Stmt>) {
        for &(value, seed) in &custom.seeds {
            let Some(bar) = self.adjoints[value as usize] else {
                continue;
            };
            body.push(Stmt::Let {
                local: seed,
                init: E::Local(bar),
            });
            body.push(Stmt::Assign {
                local: bar,
                value: self.rules.constant(0.0, self.decls[value as usize].elem),
            });
        }
        body.extend_from_slice(&custom.backward.0);
        for &(argument, gradient) in &custom.gradients {
            let Some(bar) = self.adjoints[argument as usize] else {
                continue;
            };
            body.push(Stmt::Assign {
                local: bar,
                value: E::Add(Box::new(E::Local(bar)), Box::new(E::Local(gradient))),
            });
        }
    }

    /// The adjoint of a collective whose result is linear in the contributed values. Lane `j` contributed `x_j`: for a sum
    /// reduction every lane received `sum x`, so `x_j` gets the sum of the adjoints of every lane's result; for an
    /// inclusive scan lane `i` received `sum_{j <= i} x_j`, so `x_j` gets the sum of the adjoints of lanes `i >= j`, which is
    /// the total minus the exclusive prefix (an exclusive scan: the total minus the inclusive prefix). The order of the
    /// additions is that of the collective, so a float gradient is within a tolerance of the unreordered one.
    fn collective(
        &mut self,
        kind: &CollectiveKind,
        value: &E,
        (result, scope): (u32, Scope),
        out: &mut KernelFn,
        body: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(bar) = self.adjoints[result as usize] else {
            return Ok(());
        };
        let elem = self.decls[result as usize].elem;
        let taken = bound(elem, E::Local(bar), out, body);
        body.push(Stmt::Assign {
            local: bar,
            value: self.rules.constant(0.0, elem),
        });
        let lanes_taken = Taken {
            local: taken,
            elem,
            scope,
        };
        let pulled = match kind {
            CollectiveKind::Reduce(ReduceOp::Sum) => adjoint_collective(
                CollectiveKind::Reduce(ReduceOp::Sum),
                (taken, elem),
                scope,
                (out, body),
            ),
            CollectiveKind::Scan {
                op: ReduceOp::Sum,
                exclusive,
            } => scan_adjoint(*exclusive, (taken, elem), scope, (out, body)),
            CollectiveKind::Broadcast { lane } => {
                crate::reverse_lanes::broadcast(lane, lanes_taken, &self.rules, out, body)
            }
            CollectiveKind::Shuffle { mode, operand } => crate::reverse_lanes::shuffle(
                (*mode, operand),
                lanes_taken,
                &self.rules,
                out,
                body,
            )?,
            other => {
                return Err(unsupported(format!(
                    "reverse mode of the collective {other:?}"
                )));
            }
        };
        self.propagate(value, (pulled, elem), body)
    }

    /// The adjoint of one statement. `saved` is the value its local had before it.
    fn statement(
        &mut self,
        s: &Stmt,
        saved: Option<Kept>,
        out: &mut KernelFn,
        body: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        if let Stmt::Store { place, value } = s {
            return self.store(place, value, out, body);
        }
        // The reverse sweep crosses the same barrier between the adjoints of the phases it separates.
        if let Stmt::Barrier { .. } = s {
            body.push(s.clone());
            return Ok(());
        }
        if let Stmt::Collective {
            kind,
            value,
            result,
            scope,
        } = s
        {
            return self.collective(kind, value, (*result, *scope), out, body);
        }
        let Some(v) = defined(s) else {
            return Ok(());
        };
        // Take the adjoint of the new value, leaving zero for the value it replaced.
        let taken = self.adjoints[v as usize].map(|bar| {
            let elem = self.decls[v as usize].elem;
            let taken = bound(elem, E::Local(bar), out, body);
            body.push(Stmt::Assign {
                local: bar,
                value: self.rules.constant(0.0, elem),
            });
            (taken, elem)
        });
        if let Some(saved) = saved {
            let saved = saved.fetch(out, body);
            body.push(Stmt::Assign {
                local: v,
                value: E::Local(saved),
            });
        }
        let Some(taken) = taken else {
            return Ok(());
        };
        match s {
            Stmt::Let { init: value, .. } | Stmt::Assign { value, .. } => {
                self.propagate(value, taken, body)
            }
            Stmt::Load { place, .. } => {
                self.accumulate(place, taken, out, body);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The element of an adjoint buffer or allocation that belongs to `place`.
    fn adjoint_place(&self, place: &Place) -> Option<Place> {
        match place {
            Place::Logical { buffer, coords } => Some(Place::Logical {
                buffer: self.buffers.get(*buffer as usize).copied().flatten()?,
                coords: coords.clone(),
            }),
            Place::Alloc { alloc, index } => Some(Place::Alloc {
                alloc: self.allocs.get(*alloc as usize).copied().flatten()?,
                index: index.clone(),
            }),
            _ => None,
        }
    }

    /// Add the adjoint of a loaded value to the element it was loaded from.
    fn accumulate(
        &self,
        place: &Place,
        (taken, elem): (u32, ElementKind),
        out: &mut KernelFn,
        body: &mut Vec<Stmt>,
    ) {
        let Some(place) = self.adjoint_place(place) else {
            return;
        };
        // Without barriers an element of an allocation is used by one thread, so nothing orders two. Across a barrier a
        // thread reads what another stored, and several add to its adjoint.
        if self.shared && (self.phased || matches!(place, Place::Logical { .. })) {
            body.push(Stmt::atomic_rmw(AtomicOp::Add, place, E::Local(taken)));
            return;
        }
        let old = add_local(out, elem);
        body.push(Stmt::Load {
            local: old,
            place: place.clone(),
        });
        body.push(Stmt::Store {
            place,
            value: E::Add(Box::new(E::Local(old)), Box::new(E::Local(taken))),
        });
    }

    /// A store takes the adjoint of the element it overwrote, and passes it to what was stored.
    fn store(
        &mut self,
        place: &Place,
        value: &E,
        out: &mut KernelFn,
        body: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let Some(place) = self.adjoint_place(place) else {
            return Ok(());
        };
        let elem = self.rules.ty_of(value)?;
        let taken = add_local(out, elem);
        body.push(Stmt::Load {
            local: taken,
            place: place.clone(),
        });
        body.push(Stmt::Store {
            place,
            value: self.rules.constant(0.0, elem),
        });
        self.propagate(value, (taken, elem), body)
    }

    /// For each float local `u` that `e` reads, add `taken * de/du` to the adjoint of `u`.
    fn propagate(
        &mut self,
        e: &E,
        (taken, from): (u32, ElementKind),
        body: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        for u in 0..self.decls.len() {
            let Some(bar) = self.adjoints[u] else {
                continue;
            };
            let to = self.decls[u].elem;
            let one = self.ones.iter().find(|(k, _)| *k == to).map(|(_, l)| *l);
            self.rules.locals[u] = one;
            let partial = self.rules.derivative(e);
            self.rules.locals[u] = None;
            let Some(partial) = partial? else {
                continue;
            };
            let mut term = E::Mul(Box::new(E::Local(taken)), Box::new(partial));
            if from != to {
                term = E::Cast(Box::new(term), rounded(to));
            }
            body.push(Stmt::Assign {
                local: bar,
                value: E::Add(Box::new(E::Local(bar)), Box::new(term)),
            });
        }
        Ok(())
    }

    fn scalar_gradients(&self, body: &mut Vec<Stmt>) {
        for &(buffer, local) in &self.scalars {
            let Some(bar) = self.adjoints[local as usize] else {
                continue;
            };
            let place = Place::Logical {
                buffer,
                coords: vec![E::ConstInt(0, ElementKind::U32)],
            };
            let value = E::Local(bar);
            body.push(if self.shared {
                Stmt::atomic_rmw(AtomicOp::Add, place, value)
            } else {
                Stmt::Store { place, value }
            });
        }
    }
}
