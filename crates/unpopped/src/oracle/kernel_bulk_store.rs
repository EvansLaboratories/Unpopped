// SPDX-License-Identifier: MIT OR Apache-2.0
//! The oracle's model of a bulk copy from `Shared` to global memory (ROADMAP U88): `CopyBulkStore` reads its source at
//! issue, `BulkCommit` closes the open copies into a group, and `BulkWait` completes every group older than the newest
//! `pending` ones. In between, each destination element is marked, so any access to it is
//! `KernelTrap::BulkStoreRace`, and each source element is in flight, so a store to it traps. The destination is a
//! logged write both at issue and at completion: a thread not ordered against either one is a `DataRace`.

use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use super::kernel_mem::{AccessKind, PendingStore, ThreadCtx};
use super::{Val, elem_bits, store_val};
use crate::ir::ScalarExpr;
use crate::kernel::Place;
use unpopped_vocab::ElementKind;

fn outside() -> KernelTrap {
    KernelTrap::Unsupported("a bulk store outside run_launch")
}

impl Machine<'_> {
    /// Issue a `CopyBulkStore`.
    pub(super) fn copy_bulk_store(
        &mut self,
        dst: &Place,
        src: &Place,
        elems: u32,
        byte_mask: Option<u16>,
    ) -> Result<(), KernelTrap> {
        if matches!(dst, Place::Peer { .. }) {
            return Err(KernelTrap::Unsupported(
                "CopyBulkStore into a peer device: only an NVIDIA emitter lowers it",
            ));
        }
        let Place::Alloc { alloc, index } = src else {
            return Err(KernelTrap::Unsupported(
                "a bulk store from something other than an allocation",
            ));
        };
        let n = elems as usize;
        let (from, at) = self.alloc_run(*alloc, index, n)?;
        let vals = self.read_tile_async(*alloc, from, &at)?;
        let (buffer, off) = self.offset(dst)?;
        let KernelArg::Buffer(tb) = &self.args[buffer] else {
            unreachable!("offset() returned a buffer");
        };
        if off + n > tb.bytes.len() * 8 / elem_bits(tb.dtype) {
            return Err(KernelTrap::OutOfBounds {
                buffer: buffer as u32,
            });
        }
        let c = self.ctx.as_mut().ok_or_else(outside)?;
        c.begin_bulk_store(PendingStore {
            buffer,
            from: off,
            vals,
            alloc: *alloc,
            src: at,
            src_released: false,
            byte_mask,
        })
    }

    /// The async-proxy read of the `Shared` elements at `at`, the first of them logical element `from`.
    fn read_tile_async(
        &mut self,
        alloc: u32,
        from: i128,
        at: &[usize],
    ) -> Result<Vec<Val>, KernelTrap> {
        let mut vals = Vec::with_capacity(at.len());
        for (j, &element) in at.iter().enumerate() {
            self.require_proxy_fenced(alloc, element)?;
            let index = ScalarExpr::ConstInt(from + j as i128, ElementKind::I64);
            vals.push(self.alloc_load(alloc, &index)?);
        }
        Ok(vals)
    }

    /// Close the open bulk stores into a group.
    pub(super) fn bulk_commit(&mut self) -> Result<(), KernelTrap> {
        let c = self.ctx.as_mut().ok_or_else(outside)?;
        let open = std::mem::take(&mut c.asyncq.stores_open);
        c.asyncq.stores.push_back(open);
        Ok(())
    }

    /// Complete the oldest groups until at most `pending` remain.
    pub(super) fn bulk_wait(&mut self, pending: u32, read: bool) -> Result<(), KernelTrap> {
        if read {
            return self.bulk_wait_read(pending);
        }
        loop {
            let c = self.ctx.as_mut().ok_or_else(outside)?;
            if c.asyncq.stores.len() <= pending as usize {
                return Ok(());
            }
            for s in c.asyncq.stores.pop_front().expect("longer than pending") {
                self.finish_bulk_store(s)?;
            }
        }
    }

    /// `.read`: end the reads of the sources of the oldest groups until at most `pending` remain, and leave every
    /// group queued: its destination is still being written.
    fn bulk_wait_read(&mut self, pending: u32) -> Result<(), KernelTrap> {
        let c = self.ctx.as_mut().ok_or_else(outside)?;
        let older = c.asyncq.stores.len().saturating_sub(pending as usize);
        let mut ended = Vec::new();
        for group in c.asyncq.stores.iter_mut().take(older) {
            for s in group.iter_mut().filter(|s| !s.src_released) {
                s.src_released = true;
                ended.extend(s.src.iter().map(|&element| (s.alloc, element)));
            }
        }
        for key in ended {
            c.end_async_read(key)?;
        }
        Ok(())
    }

    /// Land one bulk store: write the destination and end the reads of the source.
    fn finish_bulk_store(&mut self, s: PendingStore) -> Result<(), KernelTrap> {
        let c = self.ctx.as_mut().ok_or_else(outside)?;
        for j in 0..s.vals.len() {
            let key = (s.buffer as u32, s.from + j);
            if let Some(a) = c.global.get_mut(&key) {
                a.bulk_store = false;
            }
            c.async_write_global(key)?;
        }
        if !s.src_released {
            for &element in &s.src {
                c.end_async_read((s.alloc, element))?;
            }
        }
        let KernelArg::Buffer(tb) = &mut self.args[s.buffer] else {
            unreachable!("a bulk store destination is a buffer");
        };
        let Some(mask) = s.byte_mask else {
            for (j, v) in s.vals.into_iter().enumerate() {
                store_val(v, tb.dtype, &mut tb.bytes, s.from + j);
            }
            return Ok(());
        };
        // `.cp_mask`: land the whole copy in a scratch image of the destination, then take only the bytes whose mask bit
        // is set. The ISA text does not say what a clear byte holds afterwards; the oracle leaves it as it was.
        let bits = elem_bits(tb.dtype);
        let start = s.from * bits;
        if bits % 8 != 0 || start % 8 != 0 {
            return Err(KernelTrap::Unsupported(
                "a masked bulk store of an element narrower than a byte",
            ));
        }
        let mut image = tb.bytes.clone();
        for (j, v) in s.vals.into_iter().enumerate() {
            store_val(v, tb.dtype, &mut image, s.from + j);
        }
        let first = start / 8;
        let len = s.src.len() * bits / 8;
        for b in 0..len {
            if mask >> (b % 16) & 1 == 1 {
                tb.bytes[first + b] = image[first + b];
            }
        }
        Ok(())
    }
}

impl ThreadCtx<'_> {
    /// Record an issued bulk store: its destination elements are written (by the async proxy, so a generic write to one
    /// not yet fenced is refused) and stay marked, and its source elements stay in flight.
    fn begin_bulk_store(&mut self, s: PendingStore) -> Result<(), KernelTrap> {
        let buffer = s.buffer as u32;
        for j in 0..s.vals.len() {
            let key = (buffer, s.from + j);
            self.require_proxy_fenced_global(key.0, key.1)?;
            self.async_write_global(key)?;
            self.global.entry(key).or_default().bulk_store = true;
        }
        for &element in &s.src {
            self.block
                .log
                .entry((s.alloc, element))
                .or_default()
                .inflight += 1;
        }
        self.asyncq.stores_open.push(s);
        Ok(())
    }

    /// An async-proxy write of global element `key` by this thread: it leaves nothing for a proxy fence to order.
    fn async_write_global(&mut self, key: (u32, usize)) -> Result<(), KernelTrap> {
        self.log_global(key, AccessKind::Write, false)?;
        if let Some(a) = self.global.get_mut(&key) {
            a.unfenced = None;
        }
        Ok(())
    }
}
