// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Release/acquire edges for the launch interpreter** (ROADMAP U4 S4; `docs/question-u4-memory-model.md`, option A,
//! ruled by CireSnave 2026-11-03): the race rule of `kernel_mem` classifies a program; this adds the one thing it
//! could not say, that an atomic with a memory order can order the plain accesses around it.
//!
//! Each thread keeps a *knowledge* clock: for every other thread, the latest access of that thread it has acquired
//! from. A release-class atomic (`Release`, `AcqRel`, `SeqCst`) on an element leaves a record on that element: the
//! thread's knowledge plus its own latest access, and the scope it was issued at. An acquire-class atomic
//! (`Acquire`, `AcqRel`, `SeqCst`) on the element joins the records into the reader's knowledge. A plain access `p`
//! of thread `u` is then ordered before a later access of thread `v` when `v` knows `u` up to `p`. A relaxed atomic
//! leaves the record alone (it continues the release sequence, as a read-modify-write does in C++). `SeqCst` is treated as `AcqRel`: the oracle does not model the single total
//! order (the CHANGELOG says so).
//!
//! **Scope.** An edge exists only when both atomics' scopes, the narrower of the two, contain both threads
//! (`Subgroup`: one subgroup of one block; `Block`: one block; `Device`: everything). Two atomics on one element whose
//! narrower scope does not contain both threads are a `DataRace` (the atomicity does not hold across that gap).

use std::collections::HashMap;

use crate::exec::Scope;
use crate::kernel::MemoryOrder;

/// One access: the thread, and the barrier counts it saw.
#[derive(Clone, Copy)]
pub(super) struct Stamp {
    pub(super) block: u32,
    pub(super) thread: u32,
    pub(super) sub: u32,
    pub(super) block_epoch: u32,
    pub(super) sub_epoch: u32,
    /// The access's place in the launch's sequence (`kernel_sync`), and the scope an atomic was issued at.
    pub(super) seq: u64,
    pub(super) scope: Scope,
    /// The `Device` barriers released before this access, the cluster the block is in, and the `Cluster` barriers of
    /// that cluster released before it.
    pub(super) dev_epoch: u32,
    pub(super) cluster: u32,
    pub(super) cluster_epoch: u32,
    /// The device the thread runs on, and the `System` barriers released before the access.
    pub(super) device: u32,
    pub(super) sys_epoch: u32,
}

/// One thread's identity: block, thread in block, subgroup in block, cluster of the block.
type Tid = (u32, u32, u32, u32, u32);

/// For each thread, the latest access (by sequence number) of it that the owner has acquired from.
type Clock = HashMap<Tid, u64>;

/// What a release left on an element: the releaser, the scope it was issued at, and what it knew.
#[derive(Clone)]
struct Record {
    from: Tid,
    scope: Scope,
    clock: Clock,
}

/// The block (and cluster) number that stands for a prerequisite grid in a [`Stamp`]: no running block has it.
pub(super) const PRIOR_GRID: u32 = u32::MAX;

/// The one stand-in thread of a prerequisite grid.
const PRIOR_TID: Tid = (PRIOR_GRID, 0, 0, PRIOR_GRID, 0);

/// An access of a prerequisite grid at `scope`: no barrier of this grid orders it (every epoch is the largest), so only
/// knowing the stand-in thread does.
pub(super) fn prior_stamp(scope: Scope) -> Stamp {
    Stamp {
        block: PRIOR_GRID,
        thread: 0,
        sub: 0,
        block_epoch: u32::MAX,
        sub_epoch: u32::MAX,
        seq: 1,
        scope,
        dev_epoch: u32::MAX,
        cluster: PRIOR_GRID,
        cluster_epoch: u32::MAX,
        device: 0,
        sys_epoch: u32::MAX,
    }
}

/// An element: kind (0 global buffer, 1 `Shared`), block (shared only), buffer or allocation id, element offset.
pub(super) type ElemKey = (u8, u32, u32, usize);

/// The launch-wide synchronization state.
#[derive(Default)]
pub(super) struct Edges {
    /// The grids launched so far by this grid's threads, in the order the threads launched them.
    pub(super) launched: Vec<super::kernel_launch_grid::Launched>,
    seq: u64,
    know: HashMap<Tid, Clock>,
    records: HashMap<ElemKey, Vec<Record>>,
    /// What each thread's atomic reads have seen but no acquire has taken in yet (for a later acquire fence).
    pending: HashMap<Tid, Vec<Record>>,
    /// A thread's latest release fence: its scope and what it knew then.
    fence_rel: HashMap<Tid, (Scope, Clock)>,
    /// `Device` barriers released so far, per device: every access before one is ordered before every access after it
    /// on that device, whatever the blocks.
    pub(super) dev_epoch: Vec<u32>,
    /// `System` barriers released so far: they order every access of every device.
    pub(super) sys_epoch: u32,
    /// `Cluster` barriers released so far, per cluster: they order the accesses of that cluster's blocks only.
    pub(super) cluster_epoch: Vec<u32>,
    /// Whether any acquire-class atomic has run: a block that then runs away may be waiting on a later block.
    pub(super) acquired: bool,
    /// While releases are held: each record published since, with the publisher's earlier record it replaced.
    held_releases: Option<Vec<(ElemKey, Tid, Option<Record>)>>,
}

pub(super) fn tid(s: Stamp) -> Tid {
    (s.block, s.thread, s.sub, s.cluster, s.device)
}

/// How wide a scope is: a thread, a subgroup, a block, a cluster, the device.
pub(super) fn width(s: Scope) -> u8 {
    match s {
        Scope::Thread => 0,
        Scope::Subgroup => 1,
        Scope::Warpgroup => 2,
        Scope::Block => 3,
        Scope::Cluster => 4,
        Scope::Device => 5,
        _ => 6,
    }
}

fn narrower(a: Scope, b: Scope) -> Scope {
    if width(a) <= width(b) { a } else { b }
}

/// Whether `scope` contains both threads.
pub(super) fn contains(scope: Scope, a: Tid, b: Tid) -> bool {
    match scope {
        Scope::Thread => a == b,
        Scope::Subgroup => a.0 == b.0 && a.2 == b.2,
        Scope::Warpgroup => a.0 == b.0 && a.2 / 4 == b.2 / 4,
        Scope::Block => a.0 == b.0,
        Scope::Cluster => a.3 == b.3,
        Scope::Device => a.4 == b.4,
        _ => true,
    }
}

fn join(into: &mut Clock, from: &Clock) {
    for (t, s) in from {
        let e = into.entry(*t).or_insert(0);
        *e = (*e).max(*s);
    }
}

fn releases(o: MemoryOrder) -> bool {
    matches!(
        o,
        MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
    )
}

fn acquires(o: MemoryOrder) -> bool {
    matches!(
        o,
        MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
    )
}

impl Edges {
    /// The next access sequence number (never zero).
    pub(super) fn next(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    /// Whether `now` has acquired from `prev`'s thread up to `prev`'s access.
    pub(super) fn knows(&self, now: Tid, prev: Stamp) -> bool {
        self.know
            .get(&now)
            .and_then(|c| c.get(&tid(prev)))
            .is_some_and(|s| *s >= prev.seq)
    }

    /// `me` has seen every prerequisite grid complete (`griddepcontrol.wait`).
    pub(super) fn learn_prior(&mut self, me: Tid) {
        self.know.entry(me).or_default().insert(PRIOR_TID, 1);
    }

    /// A barrier all of `members` passed: if one had seen the prerequisite grids complete, all have.
    pub(super) fn share_prior(&mut self, members: Vec<Tid>) {
        let knows = |t: &Tid| self.know.get(t).is_some_and(|c| c.contains_key(&PRIOR_TID));
        if members.iter().any(knows) {
            for t in members {
                self.learn_prior(t);
            }
        }
    }

    /// Join the records whose (narrower) scope contains the releaser and `me` into `me`'s knowledge.
    fn absorb(&mut self, me: Tid, records: &[Record], scope: Scope) {
        let mine = self.know.entry(me).or_default();
        for r in records {
            if contains(narrower(r.scope, scope), r.from, me) {
                join(mine, &r.clock);
            }
        }
    }

    /// Drop what releases left on `key` (a barrier phase nobody can still acquire from).
    pub(super) fn forget(&mut self, key: ElemKey) {
        self.records.remove(&key);
    }

    /// What `me` has acquired plus its own access `seq`: the clock a release by `me` publishes.
    fn snapshot(&self, me: Tid, seq: u64) -> Clock {
        let mut clock = self.know.get(&me).cloned().unwrap_or_default();
        clock.insert(me, seq);
        clock
    }

    /// An atomic read-modify-write by `now` on `key`: acquire from the records first, then (if it releases, or a
    /// release fence of the thread precedes it) leave one. Every record it read is also held for a later acquire fence.
    pub(super) fn atomic(
        &mut self,
        now: Stamp,
        key: ElemKey,
        (order, scope): (MemoryOrder, Scope),
    ) {
        let me = tid(now);
        let seen = self.records.get(&key).cloned().unwrap_or_default();
        if acquires(order) {
            self.acquired = true;
            self.absorb(me, &seen, scope);
        }
        let held = self.pending.entry(me).or_default();
        for r in seen {
            held.retain(|h| h.from != r.from);
            held.push(r);
        }
        let leave = if releases(order) {
            Some((scope, self.snapshot(me, now.seq)))
        } else {
            self.fence_rel
                .get(&me)
                .map(|(fs, fc)| (narrower(*fs, scope), fc.clone()))
        };
        if let Some((scope, clock)) = leave {
            // a later release by one thread knows at least what its earlier one did, so it replaces it
            let recs = self.records.entry(key).or_default();
            let prior = recs
                .iter()
                .position(|r| r.from == me)
                .map(|i| recs.remove(i));
            recs.push(Record {
                from: me,
                scope,
                clock,
            });
            if let Some(held) = &mut self.held_releases {
                held.push((key, me, prior));
            }
        }
    }

    /// Start noting what releases publish.
    pub(super) fn hold_releases(&mut self) {
        self.held_releases = Some(Vec::new());
    }

    /// Keep what was published since [`Edges::hold_releases`], or put each publisher's earlier record back.
    pub(super) fn settle_releases(&mut self, keep: bool) {
        let held = self.held_releases.take().unwrap_or_default();
        if keep {
            return;
        }
        for (key, me, prior) in held.into_iter().rev() {
            let recs = self.records.entry(key).or_default();
            recs.retain(|r| r.from != me);
            recs.extend(prior);
        }
    }

    /// A fence by `now`. An acquire fence takes in everything its earlier atomic reads saw; a release fence is what
    /// its later atomics (of any order) publish. Neither touches memory.
    pub(super) fn fence(&mut self, now: Stamp, (order, scope): (MemoryOrder, Scope)) {
        let me = tid(now);
        if acquires(order) {
            self.acquired = true;
            let held = self.pending.remove(&me).unwrap_or_default();
            self.absorb(me, &held, scope);
        }
        if releases(order) {
            let clock = self.snapshot(me, now.seq);
            self.fence_rel.insert(me, (scope, clock));
        }
    }
}
