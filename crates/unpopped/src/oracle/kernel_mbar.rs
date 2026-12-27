// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What the `mbarrier` statements do** (ROADMAP U8c, `docs/options-u8-copy-atoms.md` S3). The object's state (arrival
//! count, pending arrivals, transaction count, phase) lives in the block's `mbar` table beside the `Shared` element that
//! names it; every statement also logs an access to that element, so the race rule and the release/acquire edges of
//! `kernel_sync` apply: an arrival is a release-class atomic at `Block` scope, a successful wait an acquire-class one, an
//! initialisation a plain write. A wait that finds its phase incomplete blocks the thread (`Stop::MbarWait`, the
//! statement is re-run when the scheduler wakes it); the scheduler wakes it when the phase has completed.

use super::kernel_eval::{KernelTrap, Machine};
use super::kernel_mem::AccessKind;
use super::kernel_resume::{Frame, Stop};
use super::{Val, elem_bits};
use crate::exec::{MemorySpace, Scope};
use crate::ir::ScalarExpr;
use crate::kernel::{MemoryOrder, Place, Stmt};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

/// One `mbarrier` object.
#[derive(Clone, Copy, Debug)]
pub(super) struct MbarState {
    expected: i128,
    pending: i128,
    tx: i128,
    phase: u32,
}

impl MbarState {
    /// Whether the phase whose parity is `parity` has completed: the current phase has the other parity.
    pub(super) fn complete(&self, parity: u32) -> bool {
        self.phase % 2 != parity
    }

    /// Complete the phase when no arrival is pending and no transaction bytes are outstanding.
    fn settle(&mut self) {
        if self.pending == 0 && self.tx == 0 {
            self.phase += 1;
            self.pending = self.expected;
        }
    }
}

fn misuse(what: &'static str) -> KernelTrap {
    KernelTrap::MbarrierMisuse { what }
}

impl Machine<'_> {
    /// Run an `mbarrier` statement; `Some` when the thread must block (the statement is left to run again).
    pub(super) fn mbar_stmt<'k>(
        &mut self,
        st: &Stmt,
        stack: &mut [Frame<'k>],
    ) -> Result<Option<Stop>, KernelTrap> {
        match st {
            Stmt::MbarInit { bar, count } => self.mbar_init(bar, count)?,
            Stmt::MbarArrive { bar, tx } => {
                let tx = tx.as_ref().map(|e| self.mbar_operand(e)).transpose()?;
                self.arrive(bar, tx.unwrap_or(0))?;
            }
            Stmt::MbarArriveDrop { bar } => self.arrive_drop(bar)?,
            Stmt::Tcgen05Commit { bar } => {
                // the operations this thread issued are now tracked by the barrier: their tile reads are no longer in flight
                self.tc_retire_reads()?;
                self.arrive(bar, 0)?
            }
            Stmt::MbarCompleteTx { bar, bytes } => {
                let bytes = self.mbar_operand(bytes)?;
                self.complete_tx(bar, bytes)?;
            }
            Stmt::MbarWait { bar, parity } => return self.mbar_wait(bar, parity, stack),
            Stmt::MbarExpectTx { bar, bytes } => {
                let bytes = self.mbar_operand(bytes)?;
                self.expect_tx(bar, bytes)?;
            }
            Stmt::MbarTestWait {
                bar,
                parity,
                result,
            } => return self.mbar_test_wait(bar, parity, *result),
            Stmt::MbarInitFence => {}
            Stmt::MbarInval { bar } => {
                let key = self.mbar_key(bar, AccessKind::Write, None)?;
                self.mbar_state(key)?;
                self.mbar_table().remove(&key);
            }
            _ => unreachable!("mbar_stmt is called for an mbarrier statement"),
        }
        Ok(None)
    }

    /// Set up the barrier at `bar` with `count` expected arrivals per phase.
    fn mbar_init(&mut self, bar: &Place, count: &ScalarExpr) -> Result<(), KernelTrap> {
        let count = self.mbar_operand(count)?;
        if count < 1 {
            return Err(misuse(
                "an mbarrier initialised with an arrival count below 1",
            ));
        }
        let key = self.mbar_key(bar, AccessKind::Write, None)?;
        self.mbar_table().insert(
            key,
            MbarState {
                expected: count,
                pending: count,
                tx: 0,
                phase: 0,
            },
        );
        Ok(())
    }

    /// A release-class arrival at `bar`, first adding `tx` bytes to its transaction count.
    fn arrive(&mut self, bar: &Place, tx: i128) -> Result<(), KernelTrap> {
        let key = self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Release))?;
        let s = self.mbar_state(key)?;
        if s.pending == 0 {
            return Err(misuse("an arrival with none pending"));
        }
        s.tx += tx;
        s.pending -= 1;
        s.settle();
        Ok(())
    }

    /// A release-class arrival at `bar` that also removes this thread from the barrier: the expected count of every
    /// later phase is one lower. Dropping the last expected thread leaves a barrier no arrival can complete again.
    fn arrive_drop(&mut self, bar: &Place) -> Result<(), KernelTrap> {
        let key = self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Release))?;
        let s = self.mbar_state(key)?;
        if s.pending == 0 {
            return Err(misuse("an arrival with none pending"));
        }
        s.pending -= 1;
        s.expected -= 1;
        s.settle();
        Ok(())
    }

    /// Subtract `bytes` from the transaction count of the barrier at `bar` (a release-class access) and settle it.
    fn complete_tx(&mut self, bar: &Place, bytes: i128) -> Result<(), KernelTrap> {
        let key = self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Release))?;
        let s = self.mbar_state(key)?;
        s.tx -= bytes;
        s.settle();
        Ok(())
    }

    /// Add `bytes` to the transaction count of the barrier at `bar` (a release-class access) and settle it.
    fn expect_tx(&mut self, bar: &Place, bytes: i128) -> Result<(), KernelTrap> {
        let key = self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Release))?;
        let s = self.mbar_state(key)?;
        s.tx += bytes;
        s.settle();
        Ok(())
    }

    /// Run a `CopyBulk`: land the data at once (a logged write per element by this thread), then complete its bytes on
    /// the barrier, so a reader needs an acquire on the barrier to be ordered after the data.
    pub(super) fn copy_bulk(
        &mut self,
        dst: &Place,
        src: &Place,
        elems: u32,
        bar: &Place,
    ) -> Result<(), KernelTrap> {
        let Place::Alloc { alloc, index } = dst else {
            return Err(KernelTrap::Unsupported(
                "a bulk copy into something other than an allocation",
            ));
        };
        let Place::Alloc {
            alloc: ba,
            index: bi,
        } = bar
        else {
            return Err(KernelTrap::Unsupported(
                "an mbarrier that is not an allocation place",
            ));
        };
        let bi = self.alloc_index(*ba, bi)?;
        if !self.mbar_table().contains_key(&(*ba, bi)) {
            return Err(misuse("a bulk copy on an mbarrier never initialised"));
        }
        let n = elems as usize;
        let (from, at) = self.alloc_run(*alloc, index, n)?;
        self.require_async_source_fenced(src, n)?;
        let vals = self.read_source(src, n)?;
        let bits = vals.first().map_or(0, |v| match v {
            Val::Raw(_, dt) => elem_bits(*dt),
            _ => 0,
        });
        for (j, v) in vals.into_iter().enumerate() {
            let index = ScalarExpr::ConstInt(from + j as i128, ElementKind::I64);
            self.alloc_store(*alloc, &index, v)?;
            // a bulk copy is an async-proxy write; its completion carries the implicit generic-async fence
            self.mark_async_written(*alloc, at[j]);
        }
        let phase = self.mbar_state((*ba, bi))?.phase;
        self.mark_bulk_source(src, n, (*ba, bi), phase)?;
        self.complete_tx(bar, (bits * n / 8) as i128)
    }

    /// Run a `CopyUnpack`: land `groups` 16-byte slots at once (a logged write per byte by this thread: the 8 packed
    /// data bytes of 16 elements, low nibble = even index, then 8 zero pad bytes), then complete `groups * 16` bytes on
    /// the barrier, so a reader needs an acquire on the barrier to be ordered after the data.
    pub(super) fn copy_unpack(
        &mut self,
        dst: &Place,
        src: &Place,
        groups: u32,
        bar: &Place,
    ) -> Result<(), KernelTrap> {
        let Place::Alloc { alloc, index } = dst else {
            return Err(KernelTrap::Unsupported(
                "a tile fill into something other than an allocation",
            ));
        };
        let Place::Alloc {
            alloc: ba,
            index: bi,
        } = bar
        else {
            return Err(KernelTrap::Unsupported(
                "an mbarrier that is not an allocation place",
            ));
        };
        let bi = self.alloc_index(*ba, bi)?;
        if !self.mbar_table().contains_key(&(*ba, bi)) {
            return Err(misuse("a tile fill on an mbarrier never initialised"));
        }
        let bytes = groups as usize * 16;
        let (from, at) = self.alloc_run(*alloc, index, bytes)?;
        self.require_async_source_fenced(src, groups as usize * 16)?;
        let vals = self.read_source(src, groups as usize * 16)?;
        let nib = |v: &Val| match v {
            Val::Raw(b, _) => (*b & 0xf) as i128,
            _ => 0,
        };
        for g in 0..groups as usize {
            for j in 0..16 {
                // 8 data bytes: element 2j in the low nibble, 2j + 1 in the high one; then 8 bytes of zero padding
                let byte = if j < 8 {
                    nib(&vals[g * 16 + 2 * j]) | (nib(&vals[g * 16 + 2 * j + 1]) << 4)
                } else {
                    0
                };
                let k = g * 16 + j;
                let index = ScalarExpr::ConstInt(from + k as i128, ElementKind::I64);
                self.alloc_store(*alloc, &index, Val::Int(byte))?;
                self.mark_async_written(*alloc, at[k]);
            }
        }
        let phase = self.mbar_state((*ba, bi))?.phase;
        self.mark_bulk_source(src, bytes, (*ba, bi), phase)?;
        self.complete_tx(bar, bytes as i128)
    }

    fn mbar_wait<'k>(
        &mut self,
        bar: &Place,
        parity: &ScalarExpr,
        stack: &mut [Frame<'k>],
    ) -> Result<Option<Stop>, KernelTrap> {
        let (parity, (alloc, i), state) = self.mbar_peek(bar, parity)?;
        if !state.complete(parity) {
            // stay at this statement: the scheduler runs it again once the phase has completed
            if let Some(Frame::Seq { pc, .. }) = stack.last_mut() {
                *pc -= 1;
            }
            return Ok(Some(Stop::MbarWait {
                alloc,
                index: i,
                parity,
            }));
        }
        self.mbar_acquire(bar, state.phase)?;
        Ok(None)
    }

    /// `mbarrier.test_wait`: bind whether the phase has completed. A false answer yields to the other threads, so a
    /// thread that polls does not starve the ones it polls for.
    fn mbar_test_wait(
        &mut self,
        bar: &Place,
        parity: &ScalarExpr,
        result: u32,
    ) -> Result<Option<Stop>, KernelTrap> {
        let (parity, _, state) = self.mbar_peek(bar, parity)?;
        let done = state.complete(parity);
        if done {
            self.mbar_acquire(bar, state.phase)?;
        } else {
            self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Relaxed))?;
        }
        self.locals[result as usize] = Some(Val::Raw(u128::from(done), ElementKind::Bool));
        Ok((!done).then_some(Stop::Yield))
    }

    /// The parity operand, the table key and the current state of the barrier a wait names.
    fn mbar_peek(
        &mut self,
        bar: &Place,
        parity: &ScalarExpr,
    ) -> Result<(u32, (u32, usize), MbarState), KernelTrap> {
        let parity = self.mbar_operand(parity)?;
        let parity = u32::try_from(parity)
            .ok()
            .filter(|p| *p < 2)
            .ok_or_else(|| misuse("an mbarrier wait whose parity is not 0 or 1"))?;
        let Place::Alloc { alloc, index } = bar else {
            return Err(KernelTrap::Unsupported(
                "an mbarrier that is not an allocation place",
            ));
        };
        let i = self.alloc_index(*alloc, index)?;
        let state = *self
            .mbar_table()
            .get(&(*alloc, i))
            .ok_or_else(|| misuse("a wait on an mbarrier that was never initialised"))?;
        Ok((parity, (*alloc, i), state))
    }

    /// The acquire of a wait that saw `phase` complete: the bulk-copy sources of that phase are no longer in flight.
    fn mbar_acquire(&mut self, bar: &Place, phase: u32) -> Result<(), KernelTrap> {
        let key = self.mbar_key(bar, AccessKind::Atomic, Some(MemoryOrder::Acquire))?;
        if let Some(c) = &mut self.ctx {
            c.retire_bulk_reads(key, phase);
        }
        Ok(())
    }

    /// An integer operand of an `mbarrier` statement.
    fn mbar_operand(&mut self, e: &ScalarExpr) -> Result<i128, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(e, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("an mbarrier operand type"))?
        else {
            return Err(KernelTrap::Unsupported("a packed mbarrier operand"));
        };
        self.eval_int(e, t)
    }

    /// The table key of the barrier at `bar`, after logging the access (an atomic one at `order`, `Block` scope).
    fn mbar_key(
        &mut self,
        bar: &Place,
        kind: AccessKind,
        order: Option<MemoryOrder>,
    ) -> Result<(u32, usize), KernelTrap> {
        let Place::Alloc { alloc, index } = bar else {
            return Err(KernelTrap::Unsupported(
                "an mbarrier that is not an allocation place",
            ));
        };
        let i = self.alloc_index(*alloc, index)?;
        if let Some(o) = order {
            self.set_site(o, Scope::Block);
        }
        let c = self
            .ctx
            .as_mut()
            .expect("alloc_index found a launch context");
        c.log_shared(*alloc, i, MemorySpace::Shared, kind)?;
        Ok((*alloc, i))
    }

    fn mbar_table(&mut self) -> &mut std::collections::HashMap<(u32, usize), MbarState> {
        &mut self
            .ctx
            .as_mut()
            .expect("an mbarrier statement runs in a launch")
            .block
            .mbar
    }

    fn mbar_state(&mut self, key: (u32, usize)) -> Result<&mut MbarState, KernelTrap> {
        self.mbar_table()
            .get_mut(&key)
            .ok_or_else(|| misuse("an mbarrier used before it was initialised"))
    }
}
