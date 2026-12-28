// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The barrier-uniformity rule** (decision D-R4-5, `docs/u3-row4-scopes-and-memory-spaces.md`
//! section 4): a `Barrier` is defined only if every thread of its scope reaches it, so the checker
//! rejects one that sits under control that may differ between threads.
//!
//! A conservative taint analysis. A value is *divergent* if it reads an `Exec` leaf that differs
//! between the threads of a barrier's scope (everything but `BlockIdx`, `BlockDim` and `GridDim`,
//! which every thread of a block, and so of a subgroup, reads alike) or a `Load`
//! from global, shared or private memory, or flows from one. The analysis is flow-insensitive per
//! local (a local assigned a divergent value anywhere is divergent everywhere) and iterated to a
//! fixed point, so a value carried round a loop is still seen. A `Barrier` is rejected under an
//! `If` or `While` with a divergent condition, a `For` with a divergent bound, or after a `Break`
//! or `Continue` that sat under such control **in the same loop body** (the poison ends with its loop). It rejects some correct programs and never accepts
//! a divergent barrier; the four known over-rejections are pinned in `tests/kernel_barrier.rs`.
//!
//! **Warp-uniform control.** A second taint, *lane-divergent*, says a value may differ between the lanes of ONE subgroup. A
//! thread index is lane-divergent, but `tid >> k` and `tid / 2^k` with `2^k` equal to the subgroup size the launch STATES
//! (`with_subgroup(N, N)`, one size, not a range) are not, when the block's x extent is a multiple of that size (so a subgroup
//! lies in one row of x): every lane of a subgroup has the same warp number. A **Subgroup-scope** `Collective` is accepted
//! under control that is warp-uniform (`if (warp == 0) { shuffle }`), because only its own subgroup must reach it; a `Block`
//! barrier or collective still needs block-uniform control, and so does anything else that is a rendezvous. `lane == c` is
//! lane-divergent. A target that cannot pin the subgroup size to the launch's stated one declines the launch; the checker takes
//! the stated size as the contract.

use crate::exec::{ExecId, MemorySpace, Scope};
use crate::ir::{BinaryOp, ScalarExpr};
use crate::kernel::{
    BarrierKind, Block, CallArg, GridRegisterOp, KernelError, KernelFn, Place, PtrExpr, Stmt,
    TileShapeOp,
};
use crate::kernel_extern::ExternSig;
use crate::types::operands;
use unpopped_vocab::ElementKind;

/// Reject a `Barrier` that may not be reached by every thread of its scope.
///
/// `barrier_callees[i]` is whether function `i` of the module reaches a barrier: a `Call` of it is a barrier
/// site (it must sit in uniform control and pass uniform scalar arguments, since the callee was checked
/// with its scalar parameters uniform). `cross_callees[i]` is whether it reaches a synchronization across blocks.
///
/// `entry`: nothing calls `k`, so its buffer parameters are distinct storage the launcher bound (see `read_only`).
pub(crate) fn check_barriers(
    k: &KernelFn,
    barrier_callees: &[bool],
    cross_callees: &[bool],
    externs: &[ExternSig],
    entry: bool,
) -> Result<(), KernelError> {
    walk(k, barrier_callees, cross_callees, externs, entry, None).map(|_| ())
}

/// [`check_barriers`] for one entry function, also holding every statement equal to `call` to the rule of a `Subgroup`
/// collective (all lanes of the subgroup reach it). `Ok(false)`: no statement of `k` equals `call`.
pub(crate) fn check_subgroup_site(k: &KernelFn, call: &Stmt) -> Result<bool, KernelError> {
    walk(k, &[], &[], &[], true, Some(call))
}

/// The two passes: taint to a fixed point, then check. Returns whether `site` was seen.
fn walk(
    k: &KernelFn,
    barrier_callees: &[bool],
    cross_callees: &[bool],
    externs: &[ExternSig],
    entry: bool,
    site: Option<&Stmt>,
) -> Result<bool, KernelError> {
    let across = syncs_across_blocks(&k.body, externs, cross_callees);
    let beyond = |s: &Scope| matches!(s, Scope::Device | Scope::System);
    let clustered = clustered(k);
    let mut w = Walk {
        site,
        site_seen: false,
        k,
        barrier_callees,
        externs,
        entry,
        // a work request in a clustered launch is itself a rendezvous of the cluster's blocks
        device: across || (clustered && holds_work_request(&k.body)),
        grant_differs: if clustered {
            syncs_at(&k.body, externs, cross_callees, &beyond)
        } else {
            across
        },
        divergent: vec![false; k.locals.len()],
        lane: vec![false; k.locals.len()],
        tid_like: vec![false; k.locals.len()],
        warp: stated_warp(k),
        lane_ctx: false,
        returned: false,
        returned_block: false,
        changed: false,
        check: false,
    };
    w.find_tid_like();
    loop {
        w.changed = false;
        w.returned = false;
        w.returned_block = false;
        w.block(&k.body, false, &mut false)?;
        if !w.changed {
            break;
        }
    }
    w.check = true;
    w.returned = false;
    w.returned_block = false;
    w.block(&k.body, false, &mut false)?;
    Ok(w.site_seen)
}

/// The expressions a `TileLoad` or a `TileStore` evaluates: its place's indices, the row stride and the origin.
fn moved<'a>(
    place: &'a Place,
    per_row: &'a ScalarExpr,
    origin: &'a [ScalarExpr; 2],
) -> Vec<&'a ScalarExpr> {
    let mut v: Vec<&ScalarExpr> = match place {
        Place::Alloc { index, .. } => vec![index],
        Place::Logical { coords, .. } => coords.iter().collect(),
        _ => Vec::new(),
    };
    v.push(per_row);
    v.extend(origin);
    v
}

/// The tile a tile statement writes or stores, and every expression it evaluates.
fn tile_operands(st: &Stmt) -> (u32, Vec<&ScalarExpr>) {
    match st {
        Stmt::TileLoad {
            d,
            src,
            elements_per_row,
            origin,
            ..
        } => (*d, moved(src, elements_per_row, origin)),
        Stmt::TileStore {
            a,
            dst,
            elements_per_row,
            origin,
            ..
        } => (*a, moved(dst, elements_per_row, origin)),
        Stmt::TileFill { d, value } => (*d, vec![value]),
        Stmt::TileAxpby { d, alpha, beta, .. } => (*d, vec![alpha, beta]),
        Stmt::TileShape {
            d,
            op: TileShapeOp::Arange { start, step },
        } => (*d, vec![start, step]),
        Stmt::TileMma { d, .. } | Stmt::TileConvert { d, .. } | Stmt::TileShape { d, .. } => {
            (*d, Vec::new())
        }
        _ => unreachable!("tile_operands is called for a tile statement"),
    }
}

/// Whether `b` synchronizes across blocks: a `Barrier` or `Collective` of `Cluster` scope or wider, an `ExternCall`
/// declared `sync` at such a scope, or a call of a function that does (`cross_callees`). Its threads then span blocks, so a
/// value read from `BlockIdx` differs between them (the conservative rule for a `Cluster` barrier, whose blocks differ
/// within the cluster).
pub(crate) fn syncs_across_blocks(
    b: &Block,
    externs: &[ExternSig],
    cross_callees: &[bool],
) -> bool {
    let wide = |s: &Scope| matches!(s, Scope::Device | Scope::Cluster | Scope::System);
    syncs_at(b, externs, cross_callees, &wide)
}

/// Whether `b` synchronizes at a scope `wide` accepts. A call that synchronizes across blocks counts at any width.
fn syncs_at(
    b: &Block,
    externs: &[ExternSig],
    cross_callees: &[bool],
    wide: &dyn Fn(&Scope) -> bool,
) -> bool {
    let inner = |b: &Block| syncs_at(b, externs, cross_callees, wide);
    b.0.iter().any(|st| match st {
        Stmt::Barrier { scope, .. } | Stmt::Collective { scope, .. } => wide(scope),
        Stmt::ExternCall { decl, .. } => externs
            .get(*decl as usize)
            .is_some_and(|e| e.sync.as_ref().is_some_and(wide)),
        Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => cross_callees
            .get(*callee as usize)
            .copied()
            .unwrap_or(false),
        Stmt::If { then, els, .. } => inner(then) || inner(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => inner(body),
        _ => false,
    })
}

/// Whether the launch groups its blocks into clusters of more than one.
fn clustered(k: &KernelFn) -> bool {
    let dims = k.launch.as_ref().and_then(|l| l.cluster);
    dims.is_some_and(|d| d.iter().any(|&n| n > 1))
}

fn holds_work_request(b: &Block) -> bool {
    b.0.iter().any(|st| match st {
        Stmt::WorkRequest { .. } => true,
        Stmt::If { then, els, .. } => holds_work_request(then) || holds_work_request(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => holds_work_request(body),
        _ => false,
    })
}

/// The subgroup size the launch states (`min == max`) when a subgroup lies in one x-row of the block (`block.x % N == 0`).
fn stated_warp(k: &KernelFn) -> Option<u32> {
    let l = k.launch.as_ref()?;
    let s = l.subgroup?;
    (s.min == s.max && s.min >= 1 && l.block[0] % s.min == 0).then_some(s.min)
}

struct Walk<'a> {
    k: &'a KernelFn,
    barrier_callees: &'a [bool],
    externs: &'a [ExternSig],
    /// Nothing calls this function: its buffer parameters are distinct storage (`read_only` relies on it).
    entry: bool,
    /// The kernel synchronizes across blocks, so `BlockIdx` is divergent.
    device: bool,
    /// Blocks that synchronize may have been told differently whether a work request was granted: the kernel
    /// synchronizes across blocks, and beyond one cluster when it has clusters.
    grant_differs: bool,
    divergent: Vec<bool>,
    /// Per local: may differ between the lanes of one subgroup (a subset of `divergent`).
    lane: Vec<bool>,
    /// Per local: always a copy of the thread index along x (defined once, by a `Let` of `ThreadIdx(0)` or a cast of one).
    tid_like: Vec<bool>,
    /// The subgroup size the launch states, when it states exactly one and the block's x extent is a multiple of it: only then
    /// is `tid >> log2(N)` the same for every lane of a subgroup.
    warp: Option<u32>,
    /// Control reaching the statements being walked may differ between the lanes of one subgroup.
    lane_ctx: bool,
    /// A `Return` under lane-divergent control has been walked (in program order, so far): some lanes of a subgroup may have
    /// left, and a `Subgroup` collective after it would see fewer lanes than the oracle runs it over (`CollectiveAfterReturn`).
    returned: bool,
    /// The same for a `Return` under control that may differ between any two threads of the block: some of the holders of
    /// a `WorkgroupTile` may have left.
    returned_block: bool,
    changed: bool,
    check: bool,
    /// A statement every lane of a subgroup must reach ([`check_subgroup_site`]).
    site: Option<&'a Stmt>,
    site_seen: bool,
}

impl Walk<'_> {
    /// The local may differ between threads of the block and between lanes of a subgroup.
    fn mark(&mut self, local: u32) {
        self.mark_block(local);
        let l = &mut self.lane[local as usize];
        if !*l {
            *l = true;
            self.changed = true;
        }
    }

    /// The local may differ between threads of the block (not necessarily between lanes of one subgroup).
    fn mark_block(&mut self, local: u32) {
        let d = &mut self.divergent[local as usize];
        if !*d {
            *d = true;
            self.changed = true;
        }
    }

    /// Mark `local` as block-divergent when `block`, and also lane-divergent when `lane`.
    /// May the local `l` (any kind, a pointer included) differ between threads (`lane`: between the lanes of one subgroup)?
    fn local_at(&self, l: u32, lane: bool) -> bool {
        self.expr_at(&ScalarExpr::Local(l), lane)
    }

    /// May the pointer `value` names differ between threads (`lane`: between the lanes of one subgroup)? Exhaustive on purpose: a
    /// new way to make a pointer must say whether it is divergent.
    fn ptr_expr(&self, value: &PtrExpr, lane: bool) -> bool {
        let at = |e: &ScalarExpr| self.expr_at(e, lane);
        match value {
            PtrExpr::ByteView {
                byte_offset: index, ..
            }
            | PtrExpr::Base { index, .. }
            | PtrExpr::FromArray { index, .. }
            | PtrExpr::FromInt { value: index } => at(index),
            PtrExpr::Offset { from, by } => self.local_at(*from, lane) || at(by),
            PtrExpr::Select { cond, then, els } => {
                at(cond) || self.local_at(*then, lane) || self.local_at(*els, lane)
            }
            PtrExpr::Peer { from, rank } => self.local_at(*from, lane) || at(rank),
            PtrExpr::Element { array, index } => self.local_at(*array, lane) || at(index),
        }
    }

    fn mark_by(&mut self, local: u32, block: bool, lane: bool) {
        if lane {
            self.mark(local);
        } else if block {
            self.mark_block(local);
        }
    }

    /// May `e` differ between threads of the block?
    fn expr(&self, e: &ScalarExpr) -> bool {
        self.expr_at(e, false)
    }

    /// May `e` differ between the lanes of one subgroup?
    fn expr_lane(&self, e: &ScalarExpr) -> bool {
        self.expr_at(e, true)
    }

    fn expr_at(&self, e: &ScalarExpr, lane: bool) -> bool {
        match e {
            // the block's index in its cluster (rank or per-axis id) is, like `BlockIdx`, the same for every thread of a block
            ScalarExpr::Exec(
                ExecId::BlockIdx(_) | ExecId::ClusterCtaRank | ExecId::ClusterCtaId(_),
            ) => self.device,
            // every lane of a subgroup is in the same subgroup, and the warpgroup is the subgroup index divided by four: a
            // function of the subgroup, so the same for every lane of one
            ScalarExpr::Exec(
                ExecId::SubgroupId | ExecId::WarpgroupId | ExecId::WarpRole { .. },
            ) if lane => false,
            // When the launch states one subgroup size and the block's x extent is a multiple of it, a subgroup lies in one
            // (y, z) row of the block, so `threadIdx.y` and `.z` are the same for every lane of a subgroup.
            ScalarExpr::Exec(ExecId::ThreadIdx(1 | 2)) if lane && self.warp.is_some() => false,
            ScalarExpr::Exec(id) => !matches!(
                id,
                ExecId::BlockDim(_)
                    | ExecId::GridDim(_)
                    | ExecId::DeviceCount
                    | ExecId::ClusterDim(_)
            ),
            ScalarExpr::Local(i) => {
                if lane {
                    self.lane[*i as usize]
                } else {
                    self.divergent[*i as usize]
                }
            }
            _ if lane && self.warp_number(e) => false,
            _ => operands(e).into_iter().any(|x| self.expr_at(x, lane)),
        }
    }

    /// Is `e` the thread index along x, or a copy of it (an integer cast, or a local that only ever holds it)?
    fn is_tid(&self, e: &ScalarExpr) -> bool {
        match e {
            ScalarExpr::Exec(ExecId::ThreadIdx(0)) => true,
            ScalarExpr::Cast(inner, spec) => {
                matches!(
                    spec.to,
                    ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
                ) && self.is_tid(inner)
            }
            ScalarExpr::Local(i) => self.tid_like[*i as usize],
            _ => false,
        }
    }

    /// Is `e` the number of the thread's subgroup: `tid >> k` or `tid / n` with `n == 2^k` the subgroup size the launch states
    /// (so every lane of a subgroup computes the same value)? A shift or divisor of any other size, and a launch that states
    /// no one size, are not. The thread index may be offset by a subgroup-uniform multiple of `n`
    /// (`(blockIdx.x * blockDim.x + tid) / n`, [`Walk::is_offset_tid`]).
    fn warp_number(&self, e: &ScalarExpr) -> bool {
        let Some(n) = self.warp else { return false };
        match e {
            ScalarExpr::Binary(BinaryOp::Shr, a, b) => {
                matches!(const_int(b), Some(k) if (0..32).contains(&k) && 1u64 << k == u64::from(n))
                    && (self.is_tid(a) || self.is_offset_tid(a, n, false))
            }
            ScalarExpr::Div(a, b) => {
                const_int(b) == Some(i128::from(n))
                    && (self.is_tid(a) || self.is_offset_tid(a, n, true))
            }
            _ => false,
        }
    }

    /// Is `e` `m + tid` (either order) with `m` the same for every lane of a subgroup and a multiple of the subgroup size
    /// `n`? A subgroup's `tid`s then lie in one `n`-aligned run of `m + tid`, which a wrapping add keeps for a power-of-two
    /// `n`, so `>> log2(n)` agrees across it. `unsigned`: the thread-index term must also be unsigned, because a truncating
    /// division of a negative sum does not agree across such a run.
    fn is_offset_tid(&self, e: &ScalarExpr, n: u32, unsigned: bool) -> bool {
        let ScalarExpr::Add(a, b) = e else {
            return false;
        };
        let tid = |t: &ScalarExpr| self.is_tid(t) && (!unsigned || self.is_unsigned_tid(t));
        let base = |m: &ScalarExpr| !self.expr_lane(m) && multiple_of(m, n);
        n.is_power_of_two() && ((tid(a) && base(b)) || (tid(b) && base(a)))
    }

    /// For an `e` that [`Walk::is_tid`]: is its type unsigned?
    fn is_unsigned_tid(&self, e: &ScalarExpr) -> bool {
        match e {
            ScalarExpr::Exec(_) => true,
            ScalarExpr::Cast(_, spec) => matches!(spec.to, ElementKind::U32 | ElementKind::U64),
            ScalarExpr::Local(i) => self.k.locals.get(*i as usize).is_some_and(|l| {
                matches!(
                    l.ty(),
                    crate::types::Ty::Scalar(ElementKind::U32 | ElementKind::U64)
                )
            }),
            _ => false,
        }
    }

    /// The locals that only ever hold the thread index along x: defined by exactly one `Let` whose initialiser is
    /// [`Walk::is_tid`], and by nothing else. The least fixed point, so a copy of a copy counts.
    fn find_tid_like(&mut self) {
        if self.warp.is_none() {
            return;
        }
        let n = self.k.locals.len();
        let mut defs = vec![0u32; n];
        let mut lets: Vec<Option<&ScalarExpr>> = vec![None; n];
        collect_defs(&self.k.body, &mut defs, &mut lets);
        loop {
            let mut grew = false;
            for l in 0..n {
                if !self.tid_like[l] && defs[l] == 1 && lets[l].is_some_and(|e| self.is_tid(e)) {
                    self.tid_like[l] = true;
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }

    /// Whether buffer parameter `buffer` is declared `Read` (the checker refuses a `Store` to it) **and** is distinct storage
    /// from every parameter this function writes, so it never changes during the launch. The distinctness is the launcher's
    /// contract for an entry function (the oracle passes distinct buffers; `BufferGuarantee::restrict` is an emitted kernel's
    /// statement of it): a function reached through a `Call` may receive one buffer under two parameters, so it gets `false`.
    fn read_only(&self, buffer: u32) -> bool {
        self.entry
            && self.k.params.get(buffer as usize).is_some_and(|p| {
                matches!(
                    p.kind,
                    crate::kernel::ParamKind::Buffer {
                        role: crate::kernel::BufferRole::Read,
                        ..
                    }
                )
            })
    }

    /// Whether a value loaded from `place` may differ between threads (`lane`: between the lanes of one subgroup).
    fn load_divergent(&self, place: &Place, lane: bool) -> bool {
        match place {
            // another block's array differs from this block's, so the value may differ between threads
            Place::ClusterPeer { .. }
            | Place::Peer { .. }
            | Place::AllocRaw { .. }
            // which base a pointer names may differ between threads: conservative
            | Place::Ptr { .. }
            | Place::PtrBytes { .. }
            | Place::View { .. }
            | Place::Tile { .. }
            | Place::Multicast { .. } => true,
            // A buffer the kernel never writes holds one value per element for the whole launch, so every thread reading the
            // same element (an index no thread-dependent value reaches) reads the same value.
            Place::Logical { buffer, coords } => {
                !self.read_only(*buffer) || coords.iter().any(|c| self.expr_at(c, lane))
            }
            Place::Raw {
                buffer,
                byte_offset,
                ..
            } => !self.read_only(*buffer) || self.expr_at(byte_offset, lane),
            Place::Alloc { alloc, index } => {
                let constant = self
                    .k
                    .allocs
                    .get(*alloc as usize)
                    .is_some_and(|a| a.space == MemorySpace::Constant);
                !constant || self.expr_at(index, lane)
            }
        }
    }

    /// Walk `b`. `div`: control reaching `b` may differ between threads. `poisoned`: a `Break` or
    /// `Continue` under such control has been seen, so what follows may be skipped by some threads.
    fn block(&mut self, b: &Block, div: bool, poisoned: &mut bool) -> Result<(), KernelError> {
        for st in &b.0 {
            self.stmt(st, div, poisoned)?;
        }
        Ok(())
    }

    /// A loop body. A `Break` or `Continue` under divergent control late in the body also skips
    /// the start of the next pass, so a body that poisons is walked again as poisoned. The poison belongs to **its loop**: a
    /// `Break` ends only the innermost loop and a `Continue` only its pass, so every thread that left or skipped meets the
    /// statements after the loop, and at loop exit the state is what it was BEFORE the loop (an outer poison stays). A `Return`
    /// is not poison here (the checker has always accepted one before a barrier and the oracle traps a stranded peer).
    fn loop_body(&mut self, b: &Block, div: bool, poisoned: &mut bool) -> Result<(), KernelError> {
        let before = *poisoned;
        let returned_before = (self.returned, self.returned_block);
        self.block(b, div, poisoned)?;
        // a lane that left (`Break`, `Continue`) or returned late in one pass is also gone at the start of the next
        if (!before && *poisoned) || returned_before != (self.returned, self.returned_block) {
            self.block(b, div, poisoned)?;
        }
        *poisoned = before;
        Ok(())
    }

    /// An `ExternCall`. A pure one's results differ between threads only if an argument does; any other effect may
    /// (a clock, a lane id), so its results are marked. A `sync` call is a barrier site: `div` is whether control
    /// reaching it may differ between threads, and its arguments must be uniform like a call's.
    fn extern_call(
        &mut self,
        decl: u32,
        args: &[ScalarExpr],
        results: &[u32],
        div: bool,
    ) -> Result<(), KernelError> {
        let sig = self.externs.get(decl as usize);
        let divergent_arg = args.iter().any(|a| self.expr(a));
        if sig.is_none_or(|s| !s.pure || divergent_arg) {
            for r in results {
                self.mark(*r);
            }
        }
        if sig.is_some_and(|s| s.sync.is_some()) && self.check && (div || divergent_arg) {
            return Err(KernelError::BarrierDivergent);
        }
        Ok(())
    }

    /// A `Call`. Its result may differ between threads (the conservative mark). A call that reaches a barrier
    /// is a barrier site: `div` is whether control reaching it may differ between threads.
    fn call(
        &mut self,
        callee: u32,
        args: &[CallArg],
        results: &[u32],
        div: bool,
    ) -> Result<(), KernelError> {
        for local in results {
            self.mark(*local);
        }
        let reaches = self
            .barrier_callees
            .get(callee as usize)
            .copied()
            .unwrap_or(false);
        let divergent_arg =
            args.iter().any(|a| match a {
                CallArg::Scalar(e) => self.expr(e),
                CallArg::Struct(vals) => vals.iter().any(|e| self.expr(e)),
                CallArg::Group(g) => self.k.groups.get(*g as usize).is_some_and(|grp| {
                    grp.locals.iter().any(|&l| self.expr(&ScalarExpr::Local(l)))
                }),
                _ => false,
            });
        if reaches && self.check && (div || divergent_arg) {
            return Err(KernelError::BarrierDivergent);
        }
        Ok(())
    }

    fn stmt(&mut self, st: &Stmt, div: bool, poisoned: &mut bool) -> Result<(), KernelError> {
        if self.check && self.site == Some(st) {
            self.site_seen = true;
            self.collective_site(Scope::Subgroup, div, self.lane_ctx || *poisoned)?;
        }
        match st {
            Stmt::Let { .. }
            | Stmt::Load { .. }
            | Stmt::MarkedLoad { .. }
            | Stmt::AtomicLoad { .. }
            | Stmt::MaskedLoad { .. }
            | Stmt::MarkedMaskedLoad { .. }
            | Stmt::Sample { .. }
            | Stmt::ImageQuery { .. }
            | Stmt::BindlessLoad { .. }
            | Stmt::LaneShuffle { .. }
            | Stmt::Assign { .. }
            | Stmt::AtomicRmw { .. }
            | Stmt::AtomicRmwL2 { .. }
            | Stmt::AtomicCas { .. }
            | Stmt::AtomicCasWeak { .. }
            | Stmt::MbarTestWait { .. }
            | Stmt::MulticastLoadReduce { .. }
            | Stmt::Collective { .. }
            | Stmt::LaneFact { .. }
            | Stmt::MaskedCollective { .. }
            | Stmt::CollectiveTuple { .. }
            | Stmt::ReadCounter { .. }
            | Stmt::ActiveMask { .. }
            | Stmt::StreamKShare { .. }
            | Stmt::WorkRequest { .. }
            | Stmt::GridRegisters { .. }
            | Stmt::Call { .. }
            | Stmt::CallTuple { .. }
            | Stmt::ExternCall { .. }
            // a pointer local is as divergent as what it is set from, and an integer or a predicate made of one is too
            | Stmt::SetPtr { .. }
            | Stmt::StorePtr { .. }
            | Stmt::PtrToInt { .. }
            | Stmt::PtrCompare { .. } => self.defines(st, div, *poisoned)?,
            Stmt::If { .. } | Stmt::For { .. } | Stmt::While { .. } => {
                self.control(st, div, poisoned)?;
            }
            Stmt::BindlessStore {
                handle, nonuniform, ..
            } => self.handle_site(handle, *nonuniform)?,
            Stmt::Store { .. }
            | Stmt::SurfaceStore { .. }
            | Stmt::ReleaseAsyncGlobal { .. }
            | Stmt::MarkedStore { .. }
            | Stmt::AtomicStore { .. }
            | Stmt::LaunchGrid { .. }
            | Stmt::MaskedStore { .. }
            | Stmt::Assume { .. }
            | Stmt::Trap
            | Stmt::Sleep { .. }
            // `check_block` refuses one that was not rewritten into scalar statements
            | Stmt::LetGroup { .. }
            | Stmt::TileBind { .. }
            | Stmt::TileMap { .. }
            | Stmt::AssignGroup { .. }
            | Stmt::StoreAggregate { .. }
            | Stmt::LoadGroup { .. }
            | Stmt::LoadLanes { .. }
            | Stmt::StoreLanes { .. }
            | Stmt::Print { .. }
            | Stmt::MatVec { .. }
            | Stmt::OuterAccumulate { .. }
            | Stmt::ScheduleHint { .. }
            | Stmt::Fence { .. }
            | Stmt::ProxyFence { .. }
            | Stmt::ClusterProxyFence { .. }
            // its mask names who takes part, so it may sit under thread-dependent control
            | Stmt::MaskedSync { .. }
            | Stmt::CopyAsync { .. }
            | Stmt::CopyBulk { .. }
            | Stmt::PrefetchBulk { .. }
            | Stmt::Prefetch { .. }
            | Stmt::CopyBulkMulticast { .. }
            | Stmt::MbarCluster { .. }
            | Stmt::CopyUnpack { .. }
            | Stmt::CopyTensor { .. }
            | Stmt::CopyTensorMulticast { .. }
            | Stmt::PrefetchTensor { .. }
            | Stmt::CopyTensorStore { .. }
            | Stmt::GatherTensor { .. }
            | Stmt::ScatterTensor { .. }
            | Stmt::TensorMapReplace { .. }
            | Stmt::TensorMapFence { .. }
            | Stmt::WgmmaFence
            | Stmt::WgmmaCommit
            | Stmt::WgmmaWait { .. }
            | Stmt::GridDepWait
            | Stmt::GridDepLaunchDependents
            | Stmt::Tcgen05Mma { .. }
            | Stmt::Tcgen05MmaPair { .. }
            | Stmt::Tcgen05Cp { .. }
            | Stmt::Tcgen05Shift { .. }
            | Stmt::Tcgen05Commit { .. }
            | Stmt::Tcgen05CommitMulticast { .. }
            | Stmt::Tcgen05Ld { .. }
            | Stmt::Tcgen05St { .. }
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. }
            | Stmt::Tcgen05RelinquishPermit
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. }
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::CopyBulkStore { .. }
            | Stmt::CopyBulkReduce { .. }
            | Stmt::CopyBulkCluster { .. }
            | Stmt::StoreAsyncCluster { .. }
            | Stmt::AsyncCopyArrive { .. }
            | Stmt::BulkCommit
            | Stmt::BulkWait { .. }
            | Stmt::MbarInit { .. }
            | Stmt::MbarArrive { .. }
            | Stmt::MbarArriveDrop { .. }
            | Stmt::MbarCompleteTx { .. }
            | Stmt::MbarExpectTx { .. }
            | Stmt::MbarInitFence
            | Stmt::MbarInval { .. }
            | Stmt::MbarWait { .. } => {}
            // A `Return` under control that may differ between the lanes of a subgroup takes some lanes out. It is no poison
            // for a barrier (the checker has always accepted one before a `Barrier`; the oracle traps a stranded peer), but
            // a `Subgroup` collective after it is refused (`CollectiveAfterReturn`).
            Stmt::Return => {
                self.returned |= self.lane_ctx;
                self.returned_block |= div || *poisoned;
            }
            // an MMA is a rendezvous of its subgroup, like a barrier; it defines no local
            Stmt::Mma { .. }
            | Stmt::RegisterBudget { .. }
            // `.sync.aligned`: the lanes of a subgroup execute it together
            | Stmt::TensorMapCopyFence { .. }
            | Stmt::Wgmma { .. }
            | Stmt::WgmmaSparse { .. }
            | Stmt::MatrixLoad { .. }
            | Stmt::MatrixStore { .. } => {
                if self.check && (div || *poisoned) {
                    return Err(KernelError::BarrierDivergent);
                }
            }
            // a `Wgmma` is a rendezvous of the warpgroup, a `Tcgen05Mma` one thread's instruction
            Stmt::MmaRawDescriptor { op, .. } => {
                if self.check && matches!(**op, Stmt::Wgmma { .. }) && (div || *poisoned) {
                    return Err(KernelError::BarrierDivergent);
                }
            }
            Stmt::TileLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::TileFill { .. }
            | Stmt::TileConvert { .. }
            | Stmt::TileAxpby { .. }
            | Stmt::TileShape { .. }
            | Stmt::TileStore { .. } => {
                if self.check && (div || *poisoned) {
                    return Err(KernelError::BarrierDivergent);
                }
                if self.check {
                    self.tile_site(st)?;
                }
            }
            Stmt::Break | Stmt::Continue => *poisoned |= div,
            // a named barrier names its participants by arrival, so it may sit under thread-dependent control
            Stmt::Barrier {
                kind: BarrierKind::Named { .. } | BarrierKind::NamedArrive { .. },
                ..
            } => {}
            Stmt::Barrier { .. } => {
                if self.check && (div || *poisoned) {
                    return Err(KernelError::BarrierDivergent);
                }
            }
        }
        Ok(())
    }

    /// The statements that define a local. `div`: control reaching it may differ between threads of the block; `poisoned`: a
    /// `Break` or `Continue` under such control precedes it (so some threads may have skipped it). The same control may or may
    /// not differ between the lanes of one subgroup (`self.lane_ctx`).
    fn defines(&mut self, st: &Stmt, div: bool, poisoned: bool) -> Result<(), KernelError> {
        let skipped = div || poisoned;
        let skipped_lane = self.lane_ctx || poisoned;
        match st {
            Stmt::Let { local, init } => {
                self.mark_by(*local, self.expr(init), self.expr_lane(init));
            }
            Stmt::LaneShuffle {
                values,
                lanes,
                results,
            } => {
                for (&i, &local) in lanes.iter().zip(results) {
                    if let Some(value) = values.get(usize::from(i)) {
                        self.mark_by(local, self.expr(value), self.expr_lane(value));
                    }
                }
            }
            Stmt::Load { local, place } => {
                self.mark_by(
                    *local,
                    self.load_divergent(place, false),
                    self.load_divergent(place, true),
                );
            }
            // another thread may write the element between two threads' reads
            Stmt::MarkedLoad { local, .. } | Stmt::AtomicLoad { local, .. } => {
                self.mark_by(*local, true, true);
            }
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            }
            | Stmt::MarkedMaskedLoad {
                local,
                place,
                mask,
                fill,
                ..
            } => {
                let block = self.load_divergent(place, false) || self.expr(mask) || self.expr(fill);
                let lane = self.load_divergent(place, true)
                    || self.expr_lane(mask)
                    || self.expr_lane(fill);
                self.mark_by(*local, block, lane);
            }
            Stmt::BindlessLoad {
                local,
                table,
                handle,
                coords,
                nonuniform,
            } => {
                self.handle_site(handle, *nonuniform)?;
                let written = table.iter().any(|b| !self.read_only(*b));
                let block = written || self.expr(handle) || coords.iter().any(|c| self.expr(c));
                let lane =
                    written || self.expr_lane(handle) || coords.iter().any(|c| self.expr_lane(c));
                self.mark_by(*local, block, lane);
            }
            // a launch-wide constant: uniform in the block and in the lane
            Stmt::ImageQuery { local, .. } => self.mark_by(*local, false, false),
            Stmt::Sample {
                local,
                buffer,
                coords,
                layer,
                ..
            } => {
                let written = !self.read_only(*buffer);
                let all = || layer.iter().chain(coords);
                let block = written || all().any(|c| self.expr(c));
                let lane = written || all().any(|c| self.expr_lane(c));
                self.mark_by(*local, block, lane);
            }
            Stmt::Assign { local, value } => {
                self.mark_by(
                    *local,
                    skipped || self.expr(value),
                    skipped_lane || self.expr_lane(value),
                );
            }
            // read at different moments by different threads, so the value may differ between them
            Stmt::MulticastLoadReduce { local, .. } => self.mark(*local),
            Stmt::Call {
                callee,
                args,
                result,
            } => self.call(*callee, args, result.as_slice(), skipped)?,
            Stmt::CallTuple {
                callee,
                args,
                results,
            } => self.call(*callee, args, results, skipped)?,
            Stmt::ExternCall {
                decl,
                args,
                results,
                ..
            } => self.extern_call(*decl, args, results, skipped)?,
            // A collective is a rendezvous like a barrier: every lane of its scope must reach it, and a lane's
            // result differs from another's.
            // Only the lanes of a `Subgroup` collective's own subgroup must reach it, so control that is warp-uniform does not
            // skip any of them; every other scope needs block-uniform control.
            // a clock differs between threads; an SM id is treated the same way (conservative)
            // no control rule; the mask differs between the paths that reach it
            Stmt::ReadCounter { result, .. } | Stmt::ActiveMask { result } => self.mark(*result),
            Stmt::StreamKShare {
                tiles,
                iters_per_tile,
                first,
                count,
            } => {
                let block = self.expr(tiles) || self.expr(iters_per_tile);
                let lane = self.expr_lane(tiles) || self.expr_lane(iters_per_tile);
                // each block has its own run
                self.mark_by(*first, block || self.device, lane);
                self.mark_by(*count, block || self.device, lane);
            }
            // The threads of a block ask as one and get the same answer, which differs only between blocks. With clusters
            // the whole cluster asks (`device` is then set, so control that depends on the block index is refused).
            Stmt::WorkRequest { granted, block } => {
                self.collective_site(Scope::Block, skipped, skipped_lane)?;
                if self.grant_differs {
                    self.mark_block(*granted);
                }
                if self.device {
                    block.iter().for_each(|&l| self.mark_block(l));
                }
            }
            Stmt::GridRegisters { op, .. } => {
                self.collective_site(Scope::Block, skipped, skipped_lane)?;
                match op {
                    GridRegisterOp::Take { granted } if self.device => self.mark_block(*granted),
                    _ => {}
                }
            }
            Stmt::LaneFact { .. } => {
                self.collective_site(Scope::Subgroup, skipped, skipped_lane)?
            }
            Stmt::Collective { result, scope, .. } => {
                self.mark(*result);
                self.collective_site(*scope, skipped, skipped_lane)?;
            }
            // its mask names who takes part: no control rule, and a lane's result is its own
            Stmt::MaskedCollective { result, .. } => self.mark(*result),
            Stmt::CollectiveTuple { results, scope, .. } => {
                for r in results {
                    self.mark(*r);
                }
                self.collective_site(*scope, skipped, skipped_lane)?;
            }
            // The old value depends on the order the threads reach the element, so it differs
            // between threads whatever the operands are: a barrier under `if old == 0` is divergent.
            Stmt::AtomicRmw { old, .. }
            | Stmt::AtomicRmwL2 { old, .. }
            | Stmt::AtomicCas { old, .. } => {
                if let Some(local) = old {
                    self.mark(*local);
                }
            }
            // whether it stored depends on the order too, and on whether it failed spuriously
            Stmt::AtomicCasWeak { old, stored, .. } => {
                self.mark(*stored);
                if let Some(local) = old {
                    self.mark(*local);
                }
            }
            // whether the phase has completed depends on when this thread asks
            Stmt::MbarTestWait { result, .. } => self.mark(*result),
            Stmt::SetPtr { local, value } => {
                self.mark_by(
                    *local,
                    self.ptr_expr(value, false),
                    self.ptr_expr(value, true),
                );
            }
            // the array local stands for every pointer stored in it: it is as divergent as the index or the pointer stored
            Stmt::StorePtr { array, index, from } => {
                let block = self.expr(index) || self.local_at(*from, false);
                let lane = self.expr_lane(index) || self.local_at(*from, true);
                self.mark_by(*array, block, lane);
            }
            Stmt::PtrToInt { local, from } => {
                self.mark_by(
                    *local,
                    self.local_at(*from, false),
                    self.local_at(*from, true),
                );
            }
            Stmt::PtrCompare {
                local, lhs, rhs, ..
            } => {
                let block = self.local_at(*lhs, false) || self.local_at(*rhs, false);
                let lane = self.local_at(*lhs, true) || self.local_at(*rhs, true);
                self.mark_by(*local, block, lane);
            }
            _ => unreachable!("defines is called for local-defining statements only"),
        }
        Ok(())
    }

    /// A bindless handle not marked `nonuniform` is the same in every lane of a subgroup.
    fn handle_site(&self, handle: &ScalarExpr, nonuniform: bool) -> Result<(), KernelError> {
        if self.check && !nonuniform && self.expr_lane(handle) {
            return Err(KernelError::TypeMismatch {
                what: "a bindless handle that may differ between the lanes of a subgroup, without `nonuniform`",
            });
        }
        Ok(())
    }

    /// What the holders of a tile owe a tile statement besides reaching it: they are all still there, and they pass the
    /// same operands. The holders are the lanes of a subgroup (`Tile`) or the threads of the block (`WorkgroupTile`).
    fn tile_site(&self, st: &Stmt) -> Result<(), KernelError> {
        let (tile, operands) = tile_operands(st);
        let block = self
            .k
            .allocs
            .get(tile as usize)
            .is_some_and(|a| a.space == MemorySpace::WorkgroupTile);
        let refuse = |why| Err(KernelError::Tile { alloc: tile, why });
        if (block && self.returned_block) || (!block && self.returned) {
            return refuse(
                "a tile statement after a Return that some holders of the tile may have taken",
            );
        }
        if operands.into_iter().any(|e| self.expr_at(e, !block)) {
            return refuse("a tile statement with an operand that may differ between its holders");
        }
        Ok(())
    }

    /// The rendezvous rule of a `Collective` or `CollectiveTuple` of `scope`: a `Subgroup` one is refused under lane-divergent
    /// control (`skipped_lane`) and after a lane-divergent `Return`; any other scope needs block-uniform control (`skipped`).
    fn collective_site(
        &self,
        scope: Scope,
        skipped: bool,
        skipped_lane: bool,
    ) -> Result<(), KernelError> {
        if !self.check {
            return Ok(());
        }
        if scope == Scope::Subgroup {
            if skipped_lane {
                return Err(KernelError::BarrierDivergent);
            }
            if self.returned {
                return Err(KernelError::CollectiveAfterReturn);
            }
        } else if skipped {
            return Err(KernelError::BarrierDivergent);
        }
        Ok(())
    }

    /// `If`, `For` and `While`: the body runs under control that may differ between threads when the
    /// condition or a bound does.
    fn control(&mut self, st: &Stmt, div: bool, poisoned: &mut bool) -> Result<(), KernelError> {
        match st {
            Stmt::If { cond, then, els } => {
                let d = div || self.expr(cond);
                let saved = self.lane_ctx;
                self.lane_ctx = saved || self.expr_lane(cond);
                let r = self
                    .block(then, d, poisoned)
                    .and_then(|()| self.block(els, d, poisoned));
                self.lane_ctx = saved;
                r?;
            }
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => {
                let bound = [start, end, step].into_iter().any(|e| self.expr(e));
                let bound_lane = [start, end, step].into_iter().any(|e| self.expr_lane(e));
                self.mark_by(*local, bound, bound_lane);
                let saved = self.lane_ctx;
                self.lane_ctx = saved || bound_lane;
                let r = self.loop_body(body, div || bound, poisoned);
                self.lane_ctx = saved;
                r?;
            }
            Stmt::While { cond, body } => {
                let d = div || self.expr(cond);
                let saved = self.lane_ctx;
                self.lane_ctx = saved || self.expr_lane(cond);
                let r = self.loop_body(body, d, poisoned);
                self.lane_ctx = saved;
                r?;
            }
            _ => unreachable!("control is called for If, For and While only"),
        }
        Ok(())
    }
}

/// The value of an integer constant, possibly under integer casts (`Cast(ConstInt(32, I32), U32)`, how a front end writes
/// `threadIdx.x / 32` with an `unsigned` thread index).
/// Is `e`, by its form, a multiple of `n`? `n` divides the block's x extent ([`stated_warp`]), so `blockDim.x` is one.
fn multiple_of(e: &ScalarExpr, n: u32) -> bool {
    match e {
        ScalarExpr::ConstInt(v, _) => v.rem_euclid(i128::from(n)) == 0,
        ScalarExpr::Exec(ExecId::BlockDim(0)) => true,
        ScalarExpr::Mul(a, b) => multiple_of(a, n) || multiple_of(b, n),
        ScalarExpr::Add(a, b) => multiple_of(a, n) && multiple_of(b, n),
        ScalarExpr::Cast(inner, spec) => {
            matches!(
                spec.to,
                ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
            ) && multiple_of(inner, n)
        }
        _ => false,
    }
}

fn const_int(e: &ScalarExpr) -> Option<i128> {
    match e {
        ScalarExpr::ConstInt(v, _) => Some(*v),
        ScalarExpr::Cast(inner, spec)
            if matches!(
                spec.to,
                ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
            ) =>
        {
            const_int(inner)
        }
        _ => None,
    }
}

/// Call `one` for each local that `st` itself defines, other than by `Let`, `If`, `For` or `While`.
fn each_defined_local(st: &Stmt, mut one: impl FnMut(u32)) {
    match st {
        Stmt::Load { local, .. }
        | Stmt::MarkedLoad { local, .. }
        | Stmt::AtomicLoad { local, .. }
        | Stmt::MaskedLoad { local, .. }
        | Stmt::MarkedMaskedLoad { local, .. }
        | Stmt::Sample { local, .. }
        | Stmt::ImageQuery { local, .. }
        | Stmt::BindlessLoad { local, .. }
        | Stmt::Assign { local, .. }
        | Stmt::MulticastLoadReduce { local, .. } => one(*local),
        Stmt::Collective { result, .. }
        | Stmt::MaskedCollective { result, .. }
        | Stmt::ReadCounter { result, .. }
        | Stmt::ActiveMask { result } => {
            one(*result);
        }
        Stmt::StreamKShare { first, count, .. } => {
            one(*first);
            one(*count);
        }
        Stmt::WorkRequest { granted, block } => {
            one(*granted);
            block.iter().for_each(|l| one(*l));
        }
        Stmt::GridRegisters {
            op: GridRegisterOp::Take { granted },
            ..
        } => one(*granted),
        Stmt::LaneShuffle { results, .. }
        | Stmt::CollectiveTuple { results, .. }
        | Stmt::CallTuple { results, .. }
        | Stmt::ExternCall { results, .. } => results.iter().for_each(|r| one(*r)),
        Stmt::Call { result, .. } => result.as_slice().iter().for_each(|r| one(*r)),
        Stmt::MbarTestWait { result, .. } => one(*result),
        Stmt::AtomicRmw { old, .. }
        | Stmt::AtomicRmwL2 { old, .. }
        | Stmt::AtomicCas { old, .. } => old.iter().for_each(|l| one(*l)),
        Stmt::AtomicCasWeak { old, stored, .. } => {
            one(*stored);
            if let Some(l) = old {
                one(*l);
            }
        }
        _ => {}
    }
}

/// Count the statements that define each local, and keep the initialiser of the `Let` that defines one.
fn collect_defs<'a>(b: &'a Block, defs: &mut [u32], lets: &mut [Option<&'a ScalarExpr>]) {
    let one = |l: u32, defs: &mut [u32]| defs[l as usize] += 1;
    for st in &b.0 {
        match st {
            Stmt::Let { local, init } => {
                one(*local, defs);
                lets[*local as usize] = Some(init);
            }
            Stmt::If { then, els, .. } => {
                collect_defs(then, defs, lets);
                collect_defs(els, defs, lets);
            }
            Stmt::For { local, body, .. } => {
                one(*local, defs);
                collect_defs(body, defs, lets);
            }
            Stmt::While { body, .. } => collect_defs(body, defs, lets),
            _ => each_defined_local(st, |l| one(l, defs)),
        }
    }
}
