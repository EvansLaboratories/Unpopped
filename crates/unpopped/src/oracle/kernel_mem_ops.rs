// SPDX-License-Identifier: MIT OR Apache-2.0
//! The [`Machine`] operations over the memory rules of `kernel_mem` (ROADMAP U35): the machine's accesses, barriers and
//! asynchronous copies. Split from `kernel_mem` so that module holds data and rules only and does not name the machine.

use super::kernel_eval::Machine;
use super::kernel_mem::*;
use super::kernel_sync::tid;
use super::kernel_trap::KernelTrap;
use super::{Val, load_val, read_elem, store_val};
use crate::exec::{ExecId, MemorySpace, Scope};
use crate::ir::ScalarExpr;
use crate::kernel::{MemoryOrder, Place};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

impl Machine<'_> {
    /// The value of an execution id for this thread.
    pub(super) fn exec_val(&self, id: ExecId) -> Result<i128, KernelTrap> {
        let c = self.ctx.as_ref().ok_or(KernelTrap::Unsupported(
            "an execution id outside run_launch",
        ))?;
        let axis = |a: u8| usize::from(a);
        Ok(i128::from(match id {
            ExecId::ThreadIdx(a) => c.thread_idx[axis(a)],
            ExecId::BlockIdx(a) => c.block_idx[axis(a)],
            ExecId::BlockDim(a) => c.launch.block[axis(a)],
            ExecId::GridDim(a) => c.launch.grid[axis(a)],
            ExecId::LaneId => c.thread_lin % c.subgroup,
            ExecId::SubgroupId => c.thread_lin / c.subgroup,
            ExecId::SubgroupSize => c.subgroup,
            ExecId::SubgroupCount => {
                let threads: u32 = c.launch.block.iter().product();
                threads.div_ceil(c.subgroup)
            }
            ExecId::DeviceRank => c.device,
            ExecId::DeviceCount => c.launch.devices,
            ExecId::ClusterCtaRank => c.launch.cluster.map_or(0, |cl| {
                let b = c.block_idx;
                (b[0] % cl[0]) + cl[0] * ((b[1] % cl[1]) + cl[1] * (b[2] % cl[2]))
            }),
            ExecId::ClusterCtaId(a) => c
                .launch
                .cluster
                .map_or(0, |cl| c.block_idx[axis(a)] % cl[axis(a)]),
            ExecId::ClusterDim(a) => c.launch.cluster.map_or(1, |cl| cl[axis(a)]),
            ExecId::WarpgroupId => c.thread_lin / (4 * c.subgroup),
            ExecId::WarpRole { .. } => {
                return Err(KernelTrap::Unsupported(
                    "a warp role: only an NVIDIA emitter lowers it",
                ));
            }
        }))
    }

    /// State the order and scope of the atomic statement about to run (a no-op outside `run_launch`).
    pub(super) fn set_site(&mut self, order: MemoryOrder, scope: Scope) {
        if let Some(c) = &mut self.ctx {
            c.site = (order, scope);
        }
    }

    /// Hold back the release/acquire effect of the atomic accesses that follow, until [`Self::settle_atomic`] knows the order.
    pub(super) fn defer_atomic(&mut self) {
        if let Some(c) = &mut self.ctx {
            c.deferred = Some(Vec::new());
        }
    }

    /// Apply the held-back atomic accesses at `order` (the statement's scope).
    pub(super) fn settle_atomic(&mut self, order: MemoryOrder) {
        if let Some(c) = &mut self.ctx {
            let scope = c.site.1;
            for (now, key) in c.deferred.take().unwrap_or_default() {
                c.sync.atomic(now, key, (order, scope));
            }
        }
    }

    /// Remember what the next access's release publishes, so [`Self::settle_releases`] can take it back.
    pub(super) fn hold_releases(&mut self) {
        if let Some(c) = &mut self.ctx {
            c.sync.hold_releases();
        }
    }

    /// Keep what was published since [`Self::hold_releases`], or take it back.
    pub(super) fn settle_releases(&mut self, keep: bool) {
        if let Some(c) = &mut self.ctx {
            c.sync.settle_releases(keep);
        }
    }

    /// A fence by this thread (a no-op outside `run_launch`): it orders through `kernel_sync`, touching no memory.
    pub(super) fn fence(&mut self, order: MemoryOrder, scope: Scope) {
        if let Some(c) = &mut self.ctx {
            let now = c.stamp(AccessKind::Read);
            c.sync.fence(now, (order, scope));
        }
    }

    /// `griddepcontrol.wait` by this thread (a no-op outside `run_launch`, and with no prerequisite grid).
    pub(super) fn grid_dep_wait(&mut self) {
        if let Some(c) = &mut self.ctx {
            let now = c.stamp(AccessKind::Read);
            c.sync.learn_prior(tid(now));
        }
    }

    /// `fence.proxy.async` over `space` by this thread (a no-op outside `run_launch`): its earlier generic writes to that space
    /// are fenced (`.async.global` limits the ordering to the global space, PTX ISA 9.5, 9.7.15.4).
    pub(super) fn proxy_fence(&mut self, space: MemorySpace) {
        if let Some(c) = &mut self.ctx {
            if space == MemorySpace::Global {
                c.proxy_fence_global_here();
            } else {
                c.proxy_fence_here();
            }
        }
    }

    /// The async-proxy read of `n` elements from `src` (the source of a `CopyBulk` or `CopyUnpack`): each global element a thread
    /// wrote through the generic proxy needs that thread's `ProxyFence` over `Global` first (a no-op outside `run_launch`, and for
    /// a raw source, whose address arithmetic names no element).
    pub(super) fn require_async_source_fenced(
        &mut self,
        src: &Place,
        n: usize,
    ) -> Result<(), KernelTrap> {
        if self.ctx.is_none() || matches!(src, Place::Raw { .. }) {
            return Ok(());
        }
        let (b, off) = self.offset(src)?;
        let Some(c) = &self.ctx else { return Ok(()) };
        (0..n).try_for_each(|j| c.require_proxy_fenced_global(b as u32, off + j))
    }

    /// Mark the `n` global elements of `src` as read by a bulk copy counted in phase `phase` of `bar` (a no-op outside
    /// `run_launch`, and for a raw source, as in [`Self::require_async_source_fenced`]).
    pub(super) fn mark_bulk_source(
        &mut self,
        src: &Place,
        n: usize,
        bar: (u32, usize),
        phase: u32,
    ) -> Result<(), KernelTrap> {
        if self.ctx.is_none() || matches!(src, Place::Raw { .. }) {
            return Ok(());
        }
        let (b, off) = self.offset(src)?;
        if let Some(c) = &mut self.ctx {
            for j in 0..n {
                c.mark_bulk_read(bar, phase, (b as u32, off + j));
            }
        }
        Ok(())
    }

    /// An async-proxy read of element `i` of `alloc` (a no-op outside `run_launch`).
    pub(super) fn require_proxy_fenced(&self, alloc: u32, i: usize) -> Result<(), KernelTrap> {
        match &self.ctx {
            Some(c) => c.require_proxy_fenced(alloc, i),
            None => Ok(()),
        }
    }

    /// A `wgmma` read element `i` of `alloc` (a no-op outside `run_launch`).
    pub(super) fn mark_async_read(&mut self, alloc: u32, i: usize) {
        if let Some(c) = &mut self.ctx {
            c.mark_async_read(alloc, i);
        }
    }

    /// `wgmma.fence` (a no-op outside `run_launch`).
    pub(super) fn wg_fence(&mut self) {
        if let Some(c) = &mut self.ctx {
            c.wg_fence = super::kernel_mem::WgFence {
                fenced: true,
                ..Default::default()
            };
        }
    }

    /// The fence a `Wgmma` needs before it (a no-op outside `run_launch`).
    pub(super) fn require_wgmma_fence(
        &mut self,
        d: u32,
        a: Option<u32>,
        shape: (u32, usize),
    ) -> Result<(), KernelTrap> {
        match &mut self.ctx {
            Some(c) => c.wg_require_fence(d, a, shape),
            None => Ok(()),
        }
    }

    /// A `Tcgen05Mma` read element `i` of `alloc` (a no-op outside `run_launch`).
    pub(super) fn mark_tcgen05_read(&mut self, alloc: u32, i: usize) {
        if let Some(c) = &mut self.ctx {
            c.mark_tcgen05_read(alloc, i);
        }
    }

    /// `tcgen05.commit` (a no-op outside `run_launch`).
    pub(super) fn tc_retire_reads(&mut self) -> Result<(), KernelTrap> {
        match &mut self.ctx {
            Some(c) => c.tc_retire_reads(),
            None => Ok(()),
        }
    }

    /// `wgmma.commit_group` (a no-op outside `run_launch`).
    pub(super) fn wg_commit_reads(&mut self) {
        if let Some(c) = &mut self.ctx {
            c.wg_commit_reads();
        }
    }

    /// `wgmma.wait_group pending` (a no-op outside `run_launch`).
    pub(super) fn wg_retire_reads(&mut self, pending: u32) -> Result<(), KernelTrap> {
        match &mut self.ctx {
            Some(c) => c.wg_retire_reads(pending),
            None => Ok(()),
        }
    }

    /// A generic store to element `i` of `alloc` (a no-op outside `run_launch`).
    pub(super) fn require_not_in_flight(&self, alloc: u32, i: usize) -> Result<(), KernelTrap> {
        match &self.ctx {
            Some(c) => c.require_not_in_flight(alloc, i),
            None => Ok(()),
        }
    }

    /// An async-proxy write landed on element `i` of `alloc` (a no-op outside `run_launch`).
    pub(super) fn mark_async_written(&mut self, alloc: u32, i: usize) {
        if let Some(c) = &mut self.ctx {
            c.mark_async_written(alloc, i);
        }
    }

    /// Log a global access by this thread (a no-op outside `run_launch`).
    pub(super) fn note_global(
        &mut self,
        buffer: usize,
        off: usize,
        kind: AccessKind,
    ) -> Result<(), KernelTrap> {
        self.note_global_write(buffer, off, kind, false)
    }

    /// [`Self::note_global`] for a store that may write the value the element already holds (`same_value`).
    pub(super) fn note_global_write(
        &mut self,
        buffer: usize,
        off: usize,
        kind: AccessKind,
        same_value: bool,
    ) -> Result<(), KernelTrap> {
        match &mut self.ctx {
            Some(c) => c.log_global((buffer as u32, off), kind, same_value),
            None => Ok(()),
        }
    }

    /// The checked element index of `index` into allocation `alloc`.
    pub(super) fn alloc_index(&self, alloc: u32, index: &ScalarExpr) -> Result<usize, KernelTrap> {
        let i = self.alloc_logical(index)?;
        self.alloc_element(alloc, i)
    }

    /// The `n` logical elements from `index`: the first one, and the checked physical element of each.
    pub(super) fn alloc_run(
        &self,
        alloc: u32,
        index: &ScalarExpr,
        n: usize,
    ) -> Result<(i128, Vec<usize>), KernelTrap> {
        let from = self.alloc_logical(index)?;
        let at = (0..n)
            .map(|j| self.alloc_element(alloc, from + j as i128))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((from, at))
    }

    /// The value of an allocation index: a logical element number, not yet checked or laid out.
    pub(super) fn alloc_logical(&self, index: &ScalarExpr) -> Result<i128, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(index, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("allocation index type"))?
        else {
            return Err(KernelTrap::Unsupported("packed allocation index"));
        };
        self.eval_int(index, t)
    }

    /// The checked physical element of logical element `i` of allocation `alloc`.
    pub(super) fn alloc_element(&self, alloc: u32, i: i128) -> Result<usize, KernelTrap> {
        let space = self.alloc_k.allocs[alloc as usize].space;
        if space == MemorySpace::Constant && self.alloc_k.allocs[alloc as usize].init.is_none() {
            return Err(KernelTrap::Unsupported(
                "a Constant allocation with no `init` (a table with no values cannot be read here)",
            ));
        }
        let c = self
            .ctx
            .as_ref()
            .ok_or(KernelTrap::Unsupported("an allocation outside run_launch"))?;
        let len = c.mem(alloc, space).map_or(0, |m| m.init.len());
        let i = usize::try_from(i)
            .ok()
            .filter(|i| *i < len)
            .ok_or(KernelTrap::AllocOutOfBounds { alloc })?;
        // a layout permutes the storage: the access, the race log, the initialised flags and the async queue all key on the
        // PHYSICAL element, so two logical elements never alias and a swizzle never hides or creates a race
        let decl = &self.alloc_k.allocs[alloc as usize];
        if decl.dyn_layout.is_some() {
            return Err(KernelTrap::Unsupported(
                "a dyn_layout is bound at the launch entry only, not in a called kernel",
            ));
        }
        let i = match &decl.layout {
            Some(l) => {
                let width = u32::try_from(types::elem_size(decl.elem)).unwrap_or(0);
                l.physical(i as i64, width)
                    .ok()
                    .and_then(|p| usize::try_from(p).ok())
                    .filter(|p| *p < len)
                    .ok_or(KernelTrap::AllocOutOfBounds { alloc })?
            }
            None => i,
        };
        if c.peer.is_none() && c.asyncq.covers(alloc, i) {
            return Err(KernelTrap::AsyncRace { alloc });
        }
        Ok(i)
    }

    /// Run `access` on the `Shared` memory of the block of this cluster with rank `block` (a
    /// [`crate::kernel::Place::ClusterPeer`]): the rank is evaluated and checked, the access then reaches that block's
    /// array and log, and the running block's own memory is used again afterwards.
    pub(super) fn on_peer<T>(
        &mut self,
        block: &ScalarExpr,
        access: impl FnOnce(&mut Self) -> Result<T, KernelTrap>,
    ) -> Result<T, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(block, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("cluster rank type"))?
        else {
            return Err(KernelTrap::Unsupported("packed cluster rank"));
        };
        let rank = self.eval_int(block, t)?;
        let c = self.ctx.as_mut().ok_or(KernelTrap::Unsupported(
            "a cluster-peer access outside run_launch",
        ))?;
        let owner = peer_block(&c.launch, c.block_idx, rank)
            .ok_or(KernelTrap::ClusterRankOutOfRange { rank })?
            + c.block_base;
        // the rank of the running block names its own array
        c.peer = (owner != c.block_lin).then_some(owner);
        let r = access(self);
        if let Some(c) = self.ctx.as_mut() {
            c.peer = None;
        }
        r
    }

    /// Every element of this thread's `Private` allocation `alloc`, in order. A trap if any was never stored.
    pub(super) fn private_all(&self, alloc: u32) -> Result<Vec<Val>, KernelTrap> {
        let c = self
            .ctx
            .as_ref()
            .ok_or(KernelTrap::Unsupported("a fragment outside run_launch"))?;
        let m = c
            .mem(alloc, MemorySpace::Private)
            .ok_or(KernelTrap::Unsupported("a fragment that is not Private"))?;
        if m.init.iter().any(|i| !i) {
            return Err(KernelTrap::UninitializedPrivate { alloc });
        }
        Ok((0..m.init.len())
            .map(|i| load_val(&m.bytes, i, m.dtype))
            .collect())
    }

    pub(super) fn alloc_load(&mut self, alloc: u32, index: &ScalarExpr) -> Result<Val, KernelTrap> {
        let i = self.alloc_index(alloc, index)?;
        let space = self.alloc_k.allocs[alloc as usize].space;
        let c = self
            .ctx
            .as_mut()
            .expect("alloc_index found a launch context");
        c.log_shared(alloc, i, space, AccessKind::Read)?;
        if space == MemorySpace::Private {
            c.wg_fence.touched.insert(alloc);
        }
        let trap = match space {
            MemorySpace::Private => KernelTrap::UninitializedPrivate { alloc },
            MemorySpace::Global => KernelTrap::UninitializedScratch { alloc },
            _ => KernelTrap::UninitializedShared { alloc },
        };
        let m = c.mem(alloc, space).expect("the space holds an instance");
        if !m.init[i] {
            return Err(trap);
        }
        Ok(load_val(&m.bytes, i, m.dtype))
    }

    /// An atomic step on a `Shared` element: logged as an atomic access (it races only with a plain
    /// access), the element must already hold a value, and `step` maps the value before to the value
    /// after. Returns the value before.
    pub(super) fn alloc_atomic(
        &mut self,
        alloc: u32,
        index: &ScalarExpr,
        step: &dyn Fn(u128, ElementKind) -> Result<Val, KernelTrap>,
    ) -> Result<Val, KernelTrap> {
        let i = self.alloc_index(alloc, index)?;
        let space = self.alloc_k.allocs[alloc as usize].space;
        if space != MemorySpace::Shared {
            return Err(KernelTrap::Unsupported("an atomic outside Shared memory"));
        }
        let c = self
            .ctx
            .as_mut()
            .expect("alloc_index found a launch context");
        c.log_shared(alloc, i, space, AccessKind::Atomic)?;
        let m = c.mem_mut(alloc, space).expect("Shared holds an instance");
        if !m.init[i] {
            return Err(KernelTrap::UninitializedShared { alloc });
        }
        let before = read_elem(&m.bytes, i, m.dtype);
        let r = step(before, m.dtype)?;
        store_val(r, m.dtype, &mut m.bytes, i);
        Ok(Val::Raw(before, m.dtype))
    }

    pub(super) fn alloc_store(
        &mut self,
        alloc: u32,
        index: &ScalarExpr,
        v: Val,
    ) -> Result<(), KernelTrap> {
        let i = self.alloc_index(alloc, index)?;
        let space = self.alloc_k.allocs[alloc as usize].space;
        let c = self
            .ctx
            .as_mut()
            .expect("alloc_index found a launch context");
        if space == MemorySpace::Private {
            c.wg_fence.touched.insert(alloc);
        }
        // whether this store writes the value the element already holds (a benign race when `Leniency` allows it)
        let same = c.mem(alloc, space).is_some_and(|m| {
            let (esz, bits) = (types::elem_size(m.dtype), types::elem_bits(m.dtype));
            let mut tmp = [0u8; 32];
            store_val(v, m.dtype, &mut tmp, 0);
            bits % 8 == 0 && m.init[i] && m.bytes[i * esz..(i + 1) * esz] == tmp[..esz]
        });
        c.log_shared_write(alloc, i, space, AccessKind::Write, same)?;
        let m = c
            .mem_mut(alloc, space)
            .expect("the space holds an instance");
        store_val(v, m.dtype, &mut m.bytes, i);
        m.init[i] = true;
        Ok(())
    }
}
