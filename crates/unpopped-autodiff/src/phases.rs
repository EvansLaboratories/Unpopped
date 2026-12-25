// SPDX-License-Identifier: MIT OR Apache-2.0
//! The barrier-uniform subset reverse mode admits (ROADMAP U54, `docs/options-u54-reverse-barriers.md`, option B).
//!
//! A kernel's own body may hold a `Barrier` at its top level, which splits it into phases. Reverse mode then runs the
//! phases backwards with the same barriers between them, and adds to the adjoint of a `Shared` or `Global` allocation
//! element with an atomic, since several threads read one element. That is sound when the allocation is **stored in
//! earlier phases than it is read**, by the thread whose own element it is:
//!
//! - every store to a float `Shared` or `Global` allocation is at the index `threadIdx.x`, so no two threads store one
//!   element;
//! - every phase that loads the allocation is later than every phase that stores it, so nothing is overwritten after it
//!   is read, and no forward value is lost;
//! - the launch is one block of a one-dimensional shape, so `threadIdx.x` names a thread.
//!
//! Anything else is refused by name, with the allocation that breaks it.

use unpopped::exec::{ExecId, MemorySpace};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, KernelFn, Place, Stmt};

use crate::AutodiffError;
use crate::reverse::unsupported;

/// What one allocation's accesses are, by phase.
#[derive(Default, Clone)]
struct Phases {
    /// The latest phase that stores it.
    last_store: Option<usize>,
    /// The earliest phase that loads it.
    first_load: Option<usize>,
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
        let (Some(store), Some(load)) = (p.last_store, p.first_load) else {
            continue;
        };
        if load <= store {
            let name = &k.allocs[i].name;
            return Err(unsupported(format!(
                "reverse mode of the allocation `{name}`, which is loaded in phase {load} and stored in phase {store} \
                 (a barrier-uniform kernel stores it in earlier phases than it loads it)"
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
            if *index != E::Exec(ExecId::ThreadIdx(0)) {
                let name = &k.allocs[*alloc as usize].name;
                return Err(unsupported(format!(
                    "reverse mode of a store to the allocation `{name}` at an index other than `threadIdx.x`"
                )));
            }
            let p = &mut seen[*alloc as usize];
            p.last_store = Some(p.last_store.map_or(phase, |old| old.max(phase)));
        }
        Stmt::Load {
            place: Place::Alloc { alloc, .. },
            ..
        } if shared_float(k, *alloc) => {
            let p = &mut seen[*alloc as usize];
            p.first_load = Some(p.first_load.map_or(phase, |old| old.min(phase)));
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

/// Whether allocation `alloc` is a `Shared` or `Global` one of float elements, the ones whose adjoint the threads share.
fn shared_float(k: &KernelFn, alloc: u32) -> bool {
    k.allocs.get(alloc as usize).is_some_and(|a| {
        matches!(a.space, MemorySpace::Shared | MemorySpace::Global) && !crate::is_integer(a.elem)
    })
}
