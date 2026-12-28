// SPDX-License-Identifier: MIT OR Apache-2.0
//! The barrier-uniform subset reverse mode admits (ROADMAP U54, `docs/options-u54-reverse-barriers.md`, option B).
//!
//! A kernel's own body may hold a `Barrier` at its top level, which splits it into phases. Reverse mode then runs the
//! phases backwards with the same barriers between them, and adds to the adjoint of a `Shared` or `Global` allocation
//! element with an atomic, since several threads read one element. That is sound when no phase both stores and loads the
//! allocation, and the thread whose own element it is does every store:
//!
//! - every store to a float `Shared` or `Global` allocation is at `threadIdx.x`, or that times a nonzero constant plus a
//!   constant, so no two threads store one element;
//! - no phase both loads and stores the allocation, so a barrier lies between a load and a later overwrite of the
//!   element it read (an overwrite needs no tape: a load puts the value in a local, which the reverse sweep reads, and the
//!   adjoint of an element is zeroed at the store, between the additions of the phases either side of it);
//! - the launch is one block of a one-dimensional shape, so `threadIdx.x` names a thread.
//!
//! Anything else is refused by name, with the allocation that breaks it.

use std::collections::BTreeSet;

use unpopped::exec::{ExecId, MemorySpace};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, KernelFn, Place, Stmt};

use crate::AutodiffError;
use crate::reverse::unsupported;

/// What one allocation's accesses are, by phase.
#[derive(Default, Clone)]
struct Phases {
    /// The phases that store it.
    stores: BTreeSet<usize>,
    /// The phases that load it.
    loads: BTreeSet<usize>,
}

/// Refuse a kernel whose barriers are not in the shape described above. A kernel with no barrier passes.
pub(crate) fn check(k: &KernelFn) -> Result<(), AutodiffError> {
    if !k.body.0.iter().any(|s| matches!(s, Stmt::Barrier { .. })) {
        return Ok(());
    }
    let one_block = k
        .launch
        .as_ref()
        .is_some_and(|l| l.grid == [1, 1, 1] && l.block[1] == 1 && l.block[2] == 1);
    if !one_block {
        return Err(unsupported(
            "reverse mode of a barrier outside a launch of one block of one dimension",
        ));
    }
    let mut seen = vec![Phases::default(); k.allocs.len()];
    let mut phase = 0;
    for s in &k.body.0 {
        if matches!(s, Stmt::Barrier { .. }) {
            phase += 1;
        } else {
            visit(k, s, phase, &mut seen)?;
        }
    }
    for (i, p) in seen.iter().enumerate() {
        if let Some(phase) = p.stores.intersection(&p.loads).next() {
            let name = &k.allocs[i].name;
            return Err(unsupported(format!(
                "reverse mode of the allocation `{name}`, which is both loaded and stored in phase {phase} \
                 (a barrier-uniform kernel keeps the loads and the stores of an allocation in different phases)"
            )));
        }
    }
    Ok(())
}

fn visit(k: &KernelFn, s: &Stmt, phase: usize, seen: &mut [Phases]) -> Result<(), AutodiffError> {
    match s {
        Stmt::Store {
            place: Place::Alloc { alloc, index },
            ..
        } if shared_float(k, *alloc) => {
            if !owned_index(index) {
                let name = &k.allocs[*alloc as usize].name;
                return Err(unsupported(format!(
                    "reverse mode of a store to the allocation `{name}` at an index other than `threadIdx.x` times a nonzero constant plus a constant"
                )));
            }
            let p = &mut seen[*alloc as usize];
            p.stores.insert(phase);
        }
        Stmt::Load {
            place: Place::Alloc { alloc, .. },
            ..
        } if shared_float(k, *alloc) => {
            let p = &mut seen[*alloc as usize];
            p.loads.insert(phase);
        }
        Stmt::If { then, els, .. } => {
            visit_block(k, then, phase, seen)?;
            visit_block(k, els, phase, seen)?;
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => visit_block(k, body, phase, seen)?,
        _ => {}
    }
    Ok(())
}

fn visit_block(
    k: &KernelFn,
    b: &Block,
    phase: usize,
    seen: &mut [Phases],
) -> Result<(), AutodiffError> {
    b.0.iter().try_for_each(|s| visit(k, s, phase, seen))
}

/// Whether `e` names one element per thread of the one-dimensional block: `threadIdx.x`, or that times a nonzero integer
/// constant, plus an integer constant. Two threads then never store one element (the store traps if the index leaves the
/// allocation).
fn owned_index(e: &E) -> bool {
    let tid = |x: &E| *x == E::Exec(ExecId::ThreadIdx(0));
    let konst = |x: &E| matches!(x, E::ConstInt(..));
    match e {
        e if tid(e) => true,
        E::Mul(a, b) => {
            let nonzero = |x: &E| matches!(x, E::ConstInt(c, _) if *c != 0);
            (tid(a) && nonzero(b)) || (nonzero(a) && tid(b))
        }
        E::Add(a, b) => (owned_index(a) && konst(b)) || (konst(a) && owned_index(b)),
        _ => false,
    }
}

/// Whether allocation `alloc` is a `Shared` or `Global` one of float elements, the ones whose adjoint the threads share.
fn shared_float(k: &KernelFn, alloc: u32) -> bool {
    k.allocs.get(alloc as usize).is_some_and(|a| {
        matches!(a.space, MemorySpace::Shared | MemorySpace::Global) && !crate::is_integer(a.elem)
    })
}
