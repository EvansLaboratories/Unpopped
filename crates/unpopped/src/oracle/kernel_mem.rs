// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Memory for a launched kernel**: allocation storage with a stored-bit per element, the access
//! log that detects data races, and the [`Machine`] operations that use them
//! (`docs/u3-row4-scopes-and-memory-spaces.md` section 5).
//!
//! Every access is stamped with who made it and how many barriers had released around it. Two
//! accesses to one element conflict (a data race) when at least one writes and **no barrier orders
//! them**: same thread (program order), or the same block with a block barrier released between
//! them, or the same subgroup with a subgroup or block barrier released between them. Accesses by
//! different blocks are never ordered.

use std::collections::HashMap;

use unpopped_vocab::ElementKind;

use super::kernel_sync::{Edges, ElemKey, PRIOR_GRID, Stamp, contains, prior_stamp, tid};
use super::kernel_trap::KernelTrap;
use super::{Val, elem_bits, store_val};
use crate::exec::{LaunchShape, MemorySpace, Scope};
use crate::kernel::MemoryOrder;

/// Whether `prev` and `now` are unordered, so a conflict between them is a race: no barrier orders them and `now`
/// has not acquired from `prev` through a release/acquire atomic.
fn unordered(prev: Stamp, now: Stamp, sync: &Edges) -> bool {
    if prev.sys_epoch < now.sys_epoch {
        return false;
    }
    if prev.device == now.device && prev.dev_epoch < now.dev_epoch {
        return false;
    }
    if prev.cluster == now.cluster && prev.cluster_epoch < now.cluster_epoch {
        return false;
    }
    if prev.block == now.block && prev.thread == now.thread {
        return false;
    }
    if prev.block == now.block {
        let by_block = prev.block_epoch < now.block_epoch;
        let by_subgroup = prev.sub == now.sub && prev.sub_epoch < now.sub_epoch;
        if by_block || by_subgroup {
            return false;
        }
    }
    !sync.knows(tid(now), prev)
}

/// Two atomics on one element conflict when the narrower of their scopes does not contain both threads.
fn out_of_scope(prev: Stamp, now: Stamp) -> bool {
    let (a, b) = (prev.scope, now.scope);
    let narrow = if super::kernel_sync::width(a) <= super::kernel_sync::width(b) {
        a
    } else {
        b
    };
    !contains(narrow, tid(prev), tid(now))
}

/// How an access touches an element.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AccessKind {
    Read,
    Write,
    /// An atomic read-modify-write: it conflicts with a plain access, never with another atomic.
    Atomic,
}

/// What has touched one element: the last plain writer, the atomics since (one per thread) and
/// the plain readers since.
#[derive(Default)]
pub(super) struct Access {
    /// How many `wgmma` operations have read this element (an async-proxy read) and are not yet retired by a `WgmmaWait`.
    pub(super) inflight: u32,
    /// How many `tcgen05.ld`s have read this tensor cell and no `wait::ld` of their thread has completed yet.
    tmem_loads: u32,
    /// A `tcgen05.st` wrote this tensor cell and no `wait::st` of its thread has completed yet.
    tmem_store: bool,
    /// A `CopyBulkStore` is writing this global element and no `BulkWait` has completed it yet.
    pub(super) bulk_store: bool,
    /// The `(block, thread)` of a generic-proxy writer whose store no `ProxyFence` of its own has followed yet.
    pub(super) unfenced: Option<(u32, u32)>,
    writer: Option<Stamp>,
    atomics: Vec<Stamp>,
    readers: Vec<Stamp>,
}

/// Element accesses keyed by `(buffer or allocation index, element offset)`.
pub(super) type Log = HashMap<(u32, usize), Access>;

/// An access of a tensor cell while an asynchronous load or store of it is incomplete: any access after a store, a write
/// after a load.
fn require_tmem_complete(log: &Log, key: (u32, usize), kind: AccessKind) -> Result<(), KernelTrap> {
    match log.get(&key) {
        Some(a) if a.tmem_store => Err(KernelTrap::TensorStoreUnwaited { alloc: key.0 }),
        Some(a) if a.tmem_loads > 0 && kind != AccessKind::Read => {
            Err(KernelTrap::WriteToInFlightAsyncRead { alloc: key.0 })
        }
        _ => Ok(()),
    }
}

/// Record an access; [`KernelTrap::DataRace`] if it is unordered with a conflicting earlier one.
pub(super) fn touch(
    log: &mut Log,
    key: (u32, usize),
    now: Stamp,
    kind: AccessKind,
    sync: &Edges,
    same_value: bool,
) -> Result<(), KernelTrap> {
    let a = log.entry(key).or_default();
    // a write of the value the element already holds, in a launch that allows it, does not race another unordered write
    let benign = same_value && kind == AccessKind::Write;
    if !benign && a.writer.is_some_and(|w| unordered(w, now, sync)) {
        return Err(KernelTrap::DataRace);
    }
    if kind != AccessKind::Atomic && a.atomics.iter().any(|t| unordered(*t, now, sync)) {
        return Err(KernelTrap::DataRace);
    }
    if kind == AccessKind::Atomic
        && a.atomics
            .iter()
            // a prerequisite grid's atomic the thread has waited for is over, whatever its scope was
            .any(|t| out_of_scope(*t, now) && !(t.block == PRIOR_GRID && !unordered(*t, now, sync)))
    {
        return Err(KernelTrap::DataRace);
    }
    if kind != AccessKind::Read && a.readers.iter().any(|r| unordered(*r, now, sync)) {
        return Err(KernelTrap::DataRace);
    }
    match kind {
        AccessKind::Write => {
            a.unfenced = Some((now.block, now.thread));
            a.writer = Some(now);
            a.atomics.clear();
            a.readers.clear();
        }
        AccessKind::Atomic => match a
            .atomics
            .iter_mut()
            .find(|t| t.block == now.block && t.thread == now.thread)
        {
            Some(t) => *t = now,
            None => a.atomics.push(now),
        },
        AccessKind::Read => note_reader(a, now),
    }
    Ok(())
}

impl Access {
    /// What a later grid sees of this element's history: the same kinds of access, all by the prerequisite grid.
    fn as_prior(&self) -> Self {
        let prior = |s: &Stamp| prior_stamp(s.scope);
        Self {
            writer: self.writer.as_ref().map(prior),
            // the narrowest scope stands for all of them
            atomics: self
                .atomics
                .iter()
                .min_by_key(|s| super::kernel_sync::width(s.scope))
                .map(prior)
                .into_iter()
                .collect(),
            readers: self.readers.first().map(prior).into_iter().collect(),
            ..Self::default()
        }
    }
}

/// The log a dependent grid starts with: `log`'s elements under the buffer numbers `rename` gives them (an element of a
/// buffer it names none for is dropped).
pub(super) fn prior_log(log: &Log, rename: impl Fn(u32) -> Option<u32>) -> Log {
    log.iter()
        .filter_map(|(&(buffer, off), a)| Some(((rename(buffer)?, off), a.as_prior())))
        .collect()
}

fn note_reader(a: &mut Access, now: Stamp) {
    if let Some(r) = a
        .readers
        .iter_mut()
        .find(|r| r.block == now.block && r.thread == now.thread)
    {
        *r = now;
    } else {
        a.readers.push(now);
    }
}

/// The storage of one allocation instance, with a per-element "has been stored" bit.
pub(super) struct AllocMem {
    pub(super) dtype: ElementKind,
    pub(super) bytes: Vec<u8>,
    pub(super) init: Vec<bool>,
}

impl AllocMem {
    /// Store `v` at element `i` (the element becomes initialized).
    pub(super) fn set(&mut self, i: usize, v: Val) {
        store_val(v, self.dtype, &mut self.bytes, i);
        self.init[i] = true;
    }

    pub(super) fn new(dtype: ElementKind, len: usize) -> Self {
        Self {
            dtype,
            bytes: vec![0; (len * elem_bits(dtype)).div_ceil(8)],
            init: vec![false; len],
        }
    }

    /// An instance that starts with `values` (`AllocDecl::init`: an integer's value, a float's bit pattern, one per element), every
    /// element initialized; without `values` it is [`AllocMem::new`]. `check_kernel` proved the length and the range.
    pub(super) fn from_init(dtype: ElementKind, len: usize, values: Option<&[i128]>) -> Self {
        let mut m = Self::new(dtype, len);
        if let Some(values) = values {
            let w = elem_bits(dtype) / 8;
            for (i, v) in values.iter().enumerate().take(len) {
                m.bytes[i * w..(i + 1) * w].copy_from_slice(&v.to_le_bytes()[..w]);
                m.init[i] = true;
            }
        }
        m
    }
}

/// One block's `Shared` instances (indexed by allocation id), their access log, and the barrier
/// counts that order accesses.
pub(super) struct BlockMem {
    pub(super) shared: Vec<Option<AllocMem>>,
    pub(super) log: Log,
    /// Block barriers released so far.
    pub(super) block_epoch: u32,
    /// The elements of the block's shared pointer arrays, by local ([`crate::kernel::KernelFn::shared_pointer_arrays`]): a base and an
    /// offset, never bytes.
    pub(super) ptr_shared: HashMap<u32, Vec<Option<(crate::kernel::PtrBase, i64)>>>,
    /// Subgroup barriers released so far, per subgroup.
    pub(super) sub_epoch: Vec<u32>,
    /// The `mbarrier` objects of the block, keyed by the allocation and element that name them.
    pub(super) mbar: std::collections::HashMap<(u32, usize), super::kernel_mbar::MbarState>,
    /// The global elements each `mbarrier`'s bulk copies are still reading, with the phase that counts each copy's bytes
    /// (ROADMAP U51): each is counted in the element's `inflight` until a wait of this block covers that phase.
    pub(super) bulk_reads: HashMap<(u32, usize), Vec<(u32, (u32, usize))>>,
    /// The named barriers of the block, by id.
    pub(super) named: std::collections::HashMap<u32, super::kernel_named::NamedState>,
    /// A `Shared` store of the value the element already holds is not a race with another thread's unordered store
    /// (`Leniency::same_value_writes`).
    pub(super) same_value_writes: bool,
    /// Every floating operation rounds at its own type (`Leniency::per_op_rounding`, ROADMAP U45).
    pub(super) per_op_rounding: bool,
    /// The block's tensor-memory allocations (`tcgen05.alloc`).
    pub(super) tmem: TmemState,
}

/// The tensor-memory allocation state of one block: which `Tensor` allocations are live (and with how many columns),
/// whether the CTA gave up its right to allocate, and the column count of the latest allocation.
#[derive(Default)]
pub(super) struct TmemState {
    pub(super) live: std::collections::HashMap<u32, u32>,
    pub(super) relinquished: bool,
    pub(super) last_cols: Option<u32>,
}

impl TmemState {
    /// The block ended: every allocation must have been released (PTX ISA 9.5 9.7.18.1.2).
    pub(super) fn check_released(&self) -> Result<(), KernelTrap> {
        if self.live.is_empty() {
            Ok(())
        } else {
            Err(KernelTrap::TmemMisuse {
                what: "tensor memory still allocated when the block ended",
            })
        }
    }
}

/// The linear id of the cluster the block at `idx` belongs to (`0` when the launch has no clusters).
pub(super) fn cluster_of(launch: &LaunchShape, idx: [u32; 3]) -> u32 {
    let Some(c) = launch.cluster else { return 0 };
    let across = |a: usize| launch.grid[a] / c[a];
    ((idx[2] / c[2]) * across(1) + idx[1] / c[1]) * across(0) + idx[0] / c[0]
}

/// The linear index (`x` fastest over the grid) of the block with rank `rank` in the cluster that holds the block at
/// `idx`, or `None` when the rank is outside the cluster (`rank` counts `x` fastest, as `%cluster_ctarank` does).
pub(super) fn peer_block(launch: &LaunchShape, idx: [u32; 3], rank: i128) -> Option<u32> {
    let c = launch.cluster?;
    let size = i128::from(c[0]) * i128::from(c[1]) * i128::from(c[2]);
    if rank < 0 || rank >= size {
        return None;
    }
    let r = u32::try_from(rank).ok()?;
    let at = [r % c[0], (r / c[0]) % c[1], r / (c[0] * c[1])];
    let b = |a: usize| (idx[a] / c[a]) * c[a] + at[a];
    Some(b(0) + launch.grid[0] * (b(1) + launch.grid[1] * b(2)))
}

/// The memory of every block but the running one: those before it in linear order, then those after it. A peer access
/// reaches another block's `Shared` arrays and their access log through it.
pub(super) struct Peers<'a> {
    pub(super) before: &'a mut [BlockMem],
    pub(super) after: &'a mut [BlockMem],
}

impl Peers<'_> {
    /// The memory of block `lin` (never the running block itself).
    fn get(&mut self, lin: u32) -> &mut BlockMem {
        let me = self.before.len();
        let lin = lin as usize;
        if lin < me {
            &mut self.before[lin]
        } else {
            &mut self.after[lin - me - 1]
        }
    }

    fn get_ref(&self, lin: u32) -> &BlockMem {
        let me = self.before.len();
        let lin = lin as usize;
        if lin < me {
            &self.before[lin]
        } else {
            &self.after[lin - me - 1]
        }
    }
}

/// Everything a running thread needs to know about the launch.
pub(super) struct ThreadCtx<'a> {
    pub(super) launch: LaunchShape,
    pub(super) block_idx: [u32; 3],
    pub(super) thread_idx: [u32; 3],
    /// The block's index in the launch, devices laid end to end (`device * blocks per device + linear grid index`).
    pub(super) block_lin: u32,
    pub(super) thread_lin: u32,
    pub(super) subgroup: u32,
    /// The device this thread runs on, the launch-wide id of its cluster, the index of its device's first block, and
    /// the arguments each device owns (the stride of `args`).
    pub(super) device: u32,
    pub(super) cluster: u32,
    pub(super) block_base: u32,
    pub(super) stride: usize,
    pub(super) private: Vec<Option<AllocMem>>,
    /// This thread's `CopyAsync` copies that have not landed.
    pub(super) asyncq: AsyncQueue,
    pub(super) block: &'a mut BlockMem,
    /// The other blocks' memory, for a [`crate::kernel::Place::ClusterPeer`] access.
    pub(super) peers: Peers<'a>,
    /// The block whose `Shared` memory the access now running reaches, when it is another block's.
    pub(super) peer: Option<u32>,
    pub(super) global: &'a mut Log,
    /// This device's `Global` scratch allocations, shared by all its blocks (indexed by allocation id).
    pub(super) scratch: &'a mut [Option<AllocMem>],
    /// The global elements this thread wrote through the generic proxy that no `fence.proxy.async.global` of its own has followed
    /// (ROADMAP U51): one entry per element, so a fence visits only what this thread wrote, not the whole launch's log.
    pub(super) unfenced_global: Vec<(u32, usize)>,
    /// The `Shared` elements this thread's open (uncommitted) `wgmma` operations read, then its committed groups still in flight,
    /// oldest first (ROADMAP U51): each is counted in the element's `inflight` until a `WgmmaWait` retires its group.
    pub(super) wg_reads_open: Vec<(u32, usize)>,
    pub(super) wg_reads: std::collections::VecDeque<Vec<(u32, usize)>>,
    /// This thread's `wgmma.fence` bookkeeping.
    pub(super) wg_fence: WgFence,
    /// The `Shared` elements this thread's `Tcgen05Mma` operations read and its `Tcgen05Commit` has not yet covered (ROADMAP U51): each is
    /// counted in the element's `inflight` until the commit, the completion signal of those operations.
    pub(super) tc_reads: Vec<(u32, usize)>,
    /// The tensor cells this thread's `tcgen05.ld`s and `tcgen05.st`s have not completed.
    pub(super) tmem_loads: Vec<(u32, usize)>,
    pub(super) tmem_stores: Vec<(u32, usize)>,
    /// The launch-wide release/acquire state, and the order and scope of the atomic statement now running.
    pub(super) sync: &'a mut Edges,
    pub(super) site: (MemoryOrder, Scope),
    /// While a weak compare-and-exchange runs: its atomic accesses, whose release/acquire effect waits for the outcome.
    pub(super) deferred: Option<Vec<(Stamp, ElemKey)>>,
}

/// One `CopyAsync` copy waiting to land: where, and the values read from the source at issue.
pub(super) struct PendingCopy {
    pub(super) alloc: u32,
    /// The first logical element of the destination.
    pub(super) from: i128,
    /// The physical element of each value (an allocation's layout may scatter them).
    pub(super) at: Vec<usize>,
    pub(super) vals: Vec<Val>,
}

/// A thread's asynchronous copies: those issued since its last commit, and the committed groups, oldest first.
#[derive(Default)]
pub(super) struct AsyncQueue {
    pub(super) open: Vec<PendingCopy>,
    pub(super) groups: std::collections::VecDeque<Vec<PendingCopy>>,
    /// The `CopyBulkStore` copies, which have their own groups.
    pub(super) stores_open: Vec<PendingStore>,
    pub(super) stores: std::collections::VecDeque<Vec<PendingStore>>,
}

/// One `CopyBulkStore` that has not completed: the global elements it writes, the values read from `Shared` at issue,
/// and the `Shared` elements it is still reading.
pub(super) struct PendingStore {
    pub(super) buffer: usize,
    pub(super) from: usize,
    pub(super) vals: Vec<Val>,
    pub(super) alloc: u32,
    pub(super) src: Vec<usize>,
    /// A `.read` wait has already ended the reads of `src`.
    pub(super) src_released: bool,
    /// `.cp_mask`: bit `i` says byte `i` of every 16-byte chunk of the source is copied; `None` copies every byte.
    pub(super) byte_mask: Option<u16>,
}

impl AsyncQueue {
    /// Nothing issued is still waiting to land.
    pub(super) fn is_empty(&self) -> bool {
        self.open.is_empty()
            && self.groups.iter().all(Vec::is_empty)
            && self.stores_open.is_empty()
            && self.stores.iter().all(Vec::is_empty)
    }

    /// Whether element `i` of `alloc` is the destination of a copy that has not landed.
    pub(super) fn covers(&self, alloc: u32, i: usize) -> bool {
        self.open
            .iter()
            .chain(self.groups.iter().flatten())
            .any(|c| c.alloc == alloc && c.at.contains(&i))
    }
}

impl ThreadCtx<'_> {
    /// This thread's stamp for an access of `kind`: its barrier counts, the next sequence number, and (for an
    /// atomic) the scope it is issued at.
    pub(super) fn stamp(&mut self, kind: AccessKind) -> Stamp {
        let sub = self.thread_lin / self.subgroup;
        let cluster = self.cluster;
        Stamp {
            block: self.block_lin,
            thread: self.thread_lin,
            sub,
            block_epoch: self.block.block_epoch,
            sub_epoch: self.block.sub_epoch[sub as usize],
            seq: self.sync.next(),
            dev_epoch: self
                .sync
                .dev_epoch
                .get(self.device as usize)
                .copied()
                .unwrap_or(0),
            device: self.device,
            sys_epoch: self.sync.sys_epoch,
            cluster,
            cluster_epoch: self
                .sync
                .cluster_epoch
                .get(cluster as usize)
                .copied()
                .unwrap_or(0),
            scope: if kind == AccessKind::Atomic {
                self.site.1
            } else {
                Scope::Device
            },
        }
    }

    /// What an access does to the release/acquire state once it is logged: only an atomic does anything, acquiring
    /// and releasing by its order.
    pub(super) fn after(&mut self, now: Stamp, kind: AccessKind, key: ElemKey) {
        if kind == AccessKind::Atomic {
            if let Some(d) = &mut self.deferred {
                d.push((now, key));
            } else {
                self.sync.atomic(now, key, self.site);
            }
        }
    }

    pub(super) fn mem(&self, alloc: u32, space: MemorySpace) -> Option<&AllocMem> {
        match space {
            MemorySpace::Tensor | MemorySpace::Constant => {
                self.block.shared[alloc as usize].as_ref()
            }
            // no allocation is `ClusterShared` (`check_allocs`): a peer access is a `Shared` one in another block
            MemorySpace::ClusterShared => None,
            MemorySpace::Shared => match self.peer {
                Some(o) => self.peers.get_ref(o).shared[alloc as usize].as_ref(),
                None => self.block.shared[alloc as usize].as_ref(),
            },
            MemorySpace::Private | MemorySpace::Tile | MemorySpace::WorkgroupTile => {
                self.private[alloc as usize].as_ref()
            }
            MemorySpace::Global => self.scratch[alloc as usize].as_ref(),
            // no allocation is `Generic` (`check_allocs`)
            MemorySpace::Generic => None,
        }
    }

    pub(super) fn mem_mut(&mut self, alloc: u32, space: MemorySpace) -> Option<&mut AllocMem> {
        match space {
            MemorySpace::Tensor | MemorySpace::Constant => {
                self.block.shared[alloc as usize].as_mut()
            }
            MemorySpace::ClusterShared => None,
            MemorySpace::Shared => match self.peer {
                Some(o) => self.peers.get(o).shared[alloc as usize].as_mut(),
                None => self.block.shared[alloc as usize].as_mut(),
            },
            MemorySpace::Private | MemorySpace::Tile | MemorySpace::WorkgroupTile => {
                self.private[alloc as usize].as_mut()
            }
            MemorySpace::Global => self.scratch[alloc as usize].as_mut(),
            MemorySpace::Generic => None,
        }
    }

    /// `fence.proxy.async` by this thread: its earlier generic writes to this block's `Shared` memory are now ordered
    /// before async-proxy reads.
    pub(super) fn proxy_fence_here(&mut self) {
        let me = (self.block_lin, self.thread_lin);
        for a in self.block.log.values_mut() {
            if a.unfenced == Some(me) {
                a.unfenced = None;
            }
        }
    }

    /// A `Wgmma` of shape `shape` is about to use fragment `d` and, if `Some`, the `A` fragment `a`.
    pub(super) fn wg_require_fence(
        &mut self,
        d: u32,
        a: Option<u32>,
        shape: (u32, usize),
    ) -> Result<(), KernelTrap> {
        let f = &mut self.wg_fence;
        let stale = |alloc: u32| !f.fenced || f.touched.contains(&alloc);
        if stale(d) || f.acc.get(&d).is_some_and(|s| *s != shape) {
            return Err(KernelTrap::MissingWgmmaFence { alloc: d });
        }
        if let Some(a) = a {
            if stale(a) || f.acc.contains_key(&a) {
                return Err(KernelTrap::MissingWgmmaFence { alloc: a });
            }
        }
        f.acc.insert(d, shape);
        Ok(())
    }

    /// A `wgmma` of this thread read element `i` of `alloc` through the async proxy: it stays in flight until the `WgmmaWait` that
    /// covers its group (PTX ISA 9.5, 9.7.17.7.3).
    pub(super) fn mark_async_read(&mut self, alloc: u32, i: usize) {
        if self.peer.is_none() {
            self.block.log.entry((alloc, i)).or_default().inflight += 1;
            self.wg_reads_open.push((alloc, i));
        }
    }

    /// A `Tcgen05Mma` of this thread read element `i` of `alloc` through the async proxy: it stays in flight until this thread's next
    /// `Tcgen05Commit` (PTX ISA 9.5, 9.7.18: `tcgen05.commit` makes the mbarrier track the completion of the prior operations).
    pub(super) fn mark_tcgen05_read(&mut self, alloc: u32, i: usize) {
        if self.peer.is_none() {
            self.block.log.entry((alloc, i)).or_default().inflight += 1;
            self.tc_reads.push((alloc, i));
        }
    }

    /// This thread's `tcgen05.ld` read tensor cell `i` of `alloc`: in flight until its next `wait::ld`.
    pub(super) fn mark_tmem_load(&mut self, alloc: u32, i: usize) {
        self.block.log.entry((alloc, i)).or_default().tmem_loads += 1;
        self.tmem_loads.push((alloc, i));
    }

    /// This thread's `tcgen05.st` wrote tensor cell `i` of `alloc`: unusable until its next `wait::st`.
    pub(super) fn mark_tmem_store(&mut self, alloc: u32, i: usize) {
        self.block.log.entry((alloc, i)).or_default().tmem_store = true;
        self.tmem_stores.push((alloc, i));
    }

    /// `tcgen05.wait::ld`: each load's read **ends here** for the race detector (compare [`Self::end_async_read`]).
    pub(super) fn tmem_wait_ld(&mut self) -> Result<(), KernelTrap> {
        for (alloc, i) in std::mem::take(&mut self.tmem_loads) {
            if let Some(a) = self.block.log.get_mut(&(alloc, i)) {
                a.tmem_loads = a.tmem_loads.saturating_sub(1);
            }
            self.log_shared(alloc, i, MemorySpace::Tensor, AccessKind::Read)?;
        }
        Ok(())
    }

    /// `tcgen05.wait::st`: each store's write **lands here** for the race detector, so another thread's access must be
    /// ordered after this point.
    pub(super) fn tmem_wait_st(&mut self) -> Result<(), KernelTrap> {
        let stores = std::mem::take(&mut self.tmem_stores);
        for key in &stores {
            if let Some(a) = self.block.log.get_mut(key) {
                a.tmem_store = false;
            }
        }
        for (alloc, i) in stores {
            self.log_shared(alloc, i, MemorySpace::Tensor, AccessKind::Write)?;
        }
        Ok(())
    }

    /// `tcgen05.commit` by this thread: the operations it issued before are tracked by the barrier, so their reads are no longer in flight,
    /// and each read **ends here** for the race detector (see [`Self::end_async_read`]).
    pub(super) fn tc_retire_reads(&mut self) -> Result<(), KernelTrap> {
        for key in std::mem::take(&mut self.tc_reads) {
            self.end_async_read(key)?;
        }
        Ok(())
    }

    /// The completion of an asynchronous read of element `key`: it is no longer in flight, and it is logged as a **read by this thread
    /// at this point**, so a conflicting write that is not ordered after the completion is a `DataRace` (PTX ISA 9.5, 9.7.17.4 and 9.7.18:
    /// "The completion ... is followed by an implicit generic-async proxy fence", so a generic write is safe only when ordered after it;
    /// 8.7.1: a conflict not related in causality order is a data race). The read at issue is already logged; this is its end.
    pub(super) fn end_async_read(&mut self, key: (u32, usize)) -> Result<(), KernelTrap> {
        if let Some(a) = self.block.log.get_mut(&key) {
            a.inflight = a.inflight.saturating_sub(1);
        }
        self.log_shared(key.0, key.1, MemorySpace::Shared, AccessKind::Read)
    }

    /// `wgmma.commit_group`: the reads of the open operations become one group.
    pub(super) fn wg_commit_reads(&mut self) {
        let open = std::mem::take(&mut self.wg_reads_open);
        self.wg_reads.push_back(open);
    }

    /// `wgmma.wait_group pending`: the groups older than the newest `pending` complete, and their reads are no longer in flight.
    pub(super) fn wg_retire_reads(&mut self, pending: u32) -> Result<(), KernelTrap> {
        while self.wg_reads.len() > pending as usize {
            for key in self.wg_reads.pop_front().unwrap_or_default() {
                self.end_async_read(key)?;
            }
        }
        Ok(())
    }

    /// A bulk copy counted in phase `phase` of the barrier `bar` read global element `key`: in flight until a wait covers it.
    pub(super) fn mark_bulk_read(&mut self, bar: (u32, usize), phase: u32, key: (u32, usize)) {
        self.global.entry(key).or_default().inflight += 1;
        self.block
            .bulk_reads
            .entry(bar)
            .or_default()
            .push((phase, key));
    }

    /// A thread saw every phase of `bar` before `phase` complete: the copies those phases counted no longer read.
    pub(super) fn retire_bulk_reads(&mut self, bar: (u32, usize), phase: u32) {
        let Some(reads) = self.block.bulk_reads.get_mut(&bar) else {
            return;
        };
        let global = &mut *self.global;
        reads.retain(|(p, key)| {
            let done = *p < phase;
            if done {
                if let Some(a) = global.get_mut(key) {
                    a.inflight = a.inflight.saturating_sub(1);
                }
            }
            !done
        });
    }

    /// A generic store to element `i` of `alloc`: [`KernelTrap::WriteToInFlightAsyncRead`] while a `wgmma` still reads it.
    pub(super) fn require_not_in_flight(&self, alloc: u32, i: usize) -> Result<(), KernelTrap> {
        if self.peer.is_none()
            && self
                .block
                .log
                .get(&(alloc, i))
                .is_some_and(|a| a.inflight > 0)
        {
            return Err(KernelTrap::WriteToInFlightAsyncRead { alloc });
        }
        Ok(())
    }

    /// `fence.proxy.async.global` by this thread (ROADMAP U51): its earlier generic writes to global buffers are now ordered before
    /// async-proxy reads (PTX ISA 9.5, 9.7.15.4: a bi-directional proxy fence "take[s] effect within a single thread").
    pub(super) fn proxy_fence_global_here(&mut self) {
        let me = (self.block_lin, self.thread_lin);
        for key in std::mem::take(&mut self.unfenced_global) {
            if let Some(a) = self.global.get_mut(&key) {
                if a.unfenced == Some(me) {
                    a.unfenced = None;
                }
            }
        }
    }

    /// An async-proxy read of element `off` of global buffer `buffer`: [`KernelTrap::MissingProxyFenceGlobal`] when its last write
    /// was a generic store that no `ProxyFence` over `Global` of the writer has followed.
    pub(super) fn require_proxy_fenced_global(
        &self,
        buffer: u32,
        off: usize,
    ) -> Result<(), KernelTrap> {
        if self
            .global
            .get(&(buffer, off))
            .is_some_and(|a| a.unfenced.is_some())
        {
            return Err(KernelTrap::MissingProxyFenceGlobal { buffer });
        }
        Ok(())
    }

    /// An async-proxy write landed on element `i` of `alloc` (a `CopyBulk`): its completion carries the implicit
    /// fence, so the element is not "unfenced".
    pub(super) fn mark_async_written(&mut self, alloc: u32, i: usize) {
        if let Some(a) = self.block.log.get_mut(&(alloc, i)) {
            a.unfenced = None;
        }
    }

    /// An async-proxy read of element `i` of `alloc`: [`KernelTrap::MissingProxyFence`] when its last write was a generic
    /// store that no `ProxyFence` of the writer has followed.
    pub(super) fn require_proxy_fenced(&self, alloc: u32, i: usize) -> Result<(), KernelTrap> {
        let log = match self.peer {
            Some(_) => return Ok(()),
            None => &self.block.log,
        };
        if log.get(&(alloc, i)).is_some_and(|a| a.unfenced.is_some()) {
            return Err(KernelTrap::MissingProxyFence { alloc });
        }
        Ok(())
    }

    /// Log an access by this thread to the global element `key`.
    pub(super) fn log_global(
        &mut self,
        key: (u32, usize),
        kind: AccessKind,
        same_value: bool,
    ) -> Result<(), KernelTrap> {
        let now = self.stamp(kind);
        let same_value = same_value && self.block.same_value_writes;
        let me = Some((self.block_lin, self.thread_lin));
        let was_unfenced = self.global.get(&key).is_some_and(|a| a.unfenced == me);
        if self.global.get(&key).is_some_and(|a| a.bulk_store) {
            return Err(KernelTrap::BulkStoreRace { buffer: key.0 });
        }
        if kind == AccessKind::Write && self.global.get(&key).is_some_and(|a| a.inflight > 0) {
            return Err(KernelTrap::WriteToInFlightAsyncReadGlobal { buffer: key.0 });
        }
        touch(self.global, key, now, kind, self.sync, same_value)?;
        if kind == AccessKind::Write && !was_unfenced {
            // a generic write: this thread's `.async.global` fence must follow before an async-proxy read of it
            self.unfenced_global.push(key);
        }
        self.after(now, kind, (0, 0, key.0, key.1));
        Ok(())
    }

    /// Log an access to a `Shared` or `Global` scratch element (a no-op for the other spaces).
    pub(super) fn log_shared(
        &mut self,
        alloc: u32,
        i: usize,
        space: MemorySpace,
        kind: AccessKind,
    ) -> Result<(), KernelTrap> {
        self.log_shared_write(alloc, i, space, kind, false)
    }

    /// [`Self::log_shared`] for a store that may write the value the element already holds (`same_value`).
    pub(super) fn log_shared_write(
        &mut self,
        alloc: u32,
        i: usize,
        space: MemorySpace,
        kind: AccessKind,
        same_value: bool,
    ) -> Result<(), KernelTrap> {
        if space == MemorySpace::Global {
            // scratch lives in the global log under an id counted down from the top, so it meets no buffer parameter's,
            // and apart for each device
            let id = self.device * self.scratch.len() as u32 + alloc;
            return self.log_global((u32::MAX - id, i), kind, same_value);
        }
        let same_value = same_value && self.block.same_value_writes;
        if matches!(space, MemorySpace::Shared | MemorySpace::Tensor) {
            let now = self.stamp(kind);
            let owner = self.peer.unwrap_or(self.block_lin);
            let log = match self.peer {
                Some(o) => &mut self.peers.get(o).log,
                None => &mut self.block.log,
            };
            touch(log, (alloc, i), now, kind, self.sync, same_value)?;
            // after the race check: an unordered pair is a race, an ordered or same-thread one a missing wait
            if space == MemorySpace::Tensor {
                require_tmem_complete(log, (alloc, i), kind)?;
            }
            self.after(now, kind, (1, owner, alloc, i));
        }
        Ok(())
    }
}

/// What `wgmma.fence` ordering needs to know about one thread.
#[derive(Default)]
pub(super) struct WgFence {
    /// A fence has executed.
    pub(super) fenced: bool,
    /// `Private` allocations this thread loaded or stored since the last fence.
    pub(super) touched: std::collections::HashSet<u32>,
    /// `D` fragments a `Wgmma` used since the last fence, with its `(n, k)`.
    pub(super) acc: std::collections::HashMap<u32, (u32, usize)>,
}
