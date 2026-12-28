// SPDX-License-Identifier: MIT OR Apache-2.0
//! The serialized thread loop: a launched [`KernelFn`] spelled as serial C (ROADMAP U4 / the I3 oracle
//! promise of `docs/ir-union-design.md`; PM-approved 2026-11-02). A reference, never a performance claim.
//!
//! # Shape of the C
//!
//! ```text
//! int NAME(args) {
//!     T l0[NT]; T l1[NT]; ...                    // every local, one element per thread of a block
//!     for (bz) for (by) for (bx) {               // the blocks, one after another
//!         T sh0[N] = {0};                        // each Shared allocation, per block
//!         for (int t = 0; t < NT; ++t) { ... }   // a run of barrier-free statements, thread by thread
//!         // Barrier: the thread loop ends here, the next run starts a new one
//!         for (int t = 0; t < NT; ++t) { ... }
//!     }
//!     return 0;
//! }
//! ```
//!
//! A statement that holds a `Barrier` is **block level**: an `If` or a counted `For` whose condition or
//! bounds `check_kernel` proved uniform across the block, so they are read at thread 0 and the construct is
//! spelled once, around the thread loops of its body. The counter of such a `For` is copied into every
//! thread's element each pass.
//!
//! # What is refused (typed, [`LowerError::UnsupportedKernel`])
//!
//! A `Barrier` of a scope other than `Block`, except a `Device` barrier at the top level of the body (below); a `While` that holds a barrier; a `Break` or `Continue` that
//! leaves a loop holding a barrier; a `Return` in a kernel that has a barrier (ending one thread would
//! have to skip the barriers after it); execution ids other than `ThreadIdx`, `BlockIdx`, `BlockDim` and
//! `GridDim`; a `Constant` allocation or a dynamic extent; a block over 1024 threads;
//! `Fence`; and a `Call` of a function that reaches a barrier (a callee runs inside one thread's run, so the
//! thread loop cannot be split in it: `lower_module` refuses it).
//!
//! # `Device` barriers (0.42.14)
//!
//! A top-level `Device` barrier cuts the body into phases of the whole grid. Every block is resident, so each local
//! and each `Shared` array becomes an array of the grid (`l0_all`, `sh0_all`), and each phase is one pass over the
//! blocks (`for blk2 { for blk1 { for blk0 { l0 = &l0_all[bl*NT]; ... } } }`) running that phase's block-level code.
//! Blocks ascend within a phase, as in the oracle. A grid of more than 65536 resident threads is refused.
//!
//! # Order
//!
//! Blocks ascend (`x` fastest) and threads ascend (`x` fastest), each thread running to the next
//! barrier before the next thread starts. That is one valid order for atomics; the IR does not promise
//! it (`docs/ir-kernel-layer.md` 5a), so a test of an old value asserts properties, not this order.

use unpopped::backend::{LowerError, Spelling};
use unpopped::exec::{AllocDecl, ExecId, Extent, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{AtomicOp, BarrierKind, KernelFn, ParamKind, Place, Stmt};
use unpopped_vocab::ElementKind;

use crate::base::{Emitter, LaunchInfo, ctype, refuse, scalar_arg_of_local, scalar_args};
use crate::dynamic::{extent_expr, len_expr};

/// A block with more threads than this is refused: its per-thread local arrays live on the C stack.
const MAX_THREADS: u32 = 1024;

/// Blocks times threads that may be resident at once across a `Device` barrier.
const MAX_RESIDENT: u64 = 1 << 16;

/// A `dyn_layout` is spelled for a single-phase kernel of one device with no peer access (`dyn_layout::admit`).
pub(crate) fn admit_dyn_layout(k: &KernelFn, in_module: bool) -> Result<(), LowerError> {
    let info = LaunchInfo::of(k).expect("a launched kernel");
    let single =
        device_segments(&k.body.0).len() <= 1 && !reaches_peer(&k.body.0) && info.devices == 1;
    // an initial table (U40/U66) is declared in the per-block thread-loop body, not in the grid storage a Device barrier or a peer
    // access uses, and a callee has none: declined by name there, never a zeroed table
    if let Some(a) = k.allocs.iter().find(|a| a.init.is_some()) {
        if in_module || !single {
            return Err(refuse(format!(
                "allocation `{}` states an initial table in a callee or in a kernel with a Device barrier, a peer access or several devices",
                a.name
            )));
        }
    }
    crate::dyn_layout::admit(k, in_module, single)
}

/// Everything about a launched `k` this emitter cannot spell, refused before any text is written.
pub(crate) fn admit_launch(k: &KernelFn) -> Result<(), LowerError> {
    let info = LaunchInfo::of(k).expect("admit_launch is called for a launched kernel");
    if info.threads() == 0 || info.threads() > MAX_THREADS {
        return Err(refuse(format!(
            "a block of {} threads (1 to {MAX_THREADS} are spelled)",
            info.threads()
        )));
    }
    if k.launch
        .is_some_and(|l| l.fallback_cluster.is_some() || l.dependent_launch)
    {
        return Err(refuse(
            "a launch with a fallback cluster shape or a dependent-launch opt-in is lowered by an NVIDIA emitter only",
        ));
    }
    // asked before the allocations, so the kernel is declined by the statement's name and not by its tensor memory
    if let Some(what) = nvidia_only_statement(&k.body.0) {
        return Err(refuse(format!(
            "{what} is lowered by an NVIDIA emitter only"
        )));
    }
    for a in &k.allocs {
        admit_alloc(a)?;
    }
    let barriers = has_barrier_block(&k.body.0);
    if info.grid_dims.is_some()
        && (info.devices > 1
            || device_segments(&k.body.0).len() > 1
            || reaches_peer(&k.body.0)
            || k.allocs
                .iter()
                .any(|a| matches!(a.extent, Extent::Param(_))))
    {
        return Err(refuse(
            "a grid read from scalar arguments together with a Device barrier, a peer access, several devices or a dynamic extent",
        ));
    }
    if info.devices > 1
        && k.params
            .iter()
            .any(|p| !matches!(p.kind, ParamKind::Buffer { .. }))
    {
        return Err(refuse("a scalar parameter in a launch of several devices"));
    }
    let segments = device_segments(&k.body.0);
    if segments.len() > 1 || reaches_peer(&k.body.0) || info.devices > 1 {
        // blocks stay resident across a Device barrier, while one reaches another's Shared memory, or on several devices
        let resident = u64::from(info.devices)
            * u64::from(info.grid.iter().product::<u32>())
            * u64::from(info.threads());
        if resident > MAX_RESIDENT {
            return Err(refuse(format!(
                "{resident} resident threads across a Device barrier (at most {MAX_RESIDENT} are spelled)"
            )));
        }
    }
    segments.iter().try_for_each(|s| admit_stmts(s, barriers))
}

/// The name of the first statement of `b`, at any depth, that only an NVIDIA emitter lowers. It is asked of the whole
/// body first, because the segmenting below would spell a split `Cluster` barrier as a full one.
fn nvidia_only_statement(b: &[Stmt]) -> Option<&'static str> {
    b.iter().find_map(|s| match s {
        Stmt::Tcgen05MmaPair { .. } => {
            Some("a two-block tcgen05.mma (Stmt::Tcgen05MmaPair, cta_group::2)")
        }
        Stmt::Tcgen05Cp { .. } => Some("tcgen05.cp (Stmt::Tcgen05Cp)"),
        Stmt::MmaRawDescriptor { .. } => {
            Some("a matrix multiply given descriptor words (Stmt::MmaRawDescriptor)")
        }
        Stmt::WgmmaSparse { .. } => {
            Some("a sparse warpgroup multiply (Stmt::WgmmaSparse, wgmma.mma_async.sp)")
        }
        Stmt::Tcgen05Shift { .. } => Some("tcgen05.shift (Stmt::Tcgen05Shift)"),
        Stmt::MbarCluster { .. } => {
            Some("an mbarrier operation on other blocks (Stmt::MbarCluster)")
        }
        Stmt::CopyBulkMulticast { .. } => Some("a multicast bulk copy (Stmt::CopyBulkMulticast)"),
        Stmt::CopyBulkReduce { .. } => Some("a reducing bulk copy (Stmt::CopyBulkReduce)"),
        Stmt::CopyBulkCluster { .. } => {
            Some("a bulk copy into another block (Stmt::CopyBulkCluster)")
        }
        Stmt::AsyncCopyArrive { .. } => {
            Some("a barrier arrival after asynchronous copies (Stmt::AsyncCopyArrive)")
        }
        Stmt::StoreAsyncCluster { .. } => {
            Some("a store into another block (Stmt::StoreAsyncCluster)")
        }
        Stmt::Tcgen05CommitMulticast { .. } => {
            Some("a multicast tcgen05.commit (Stmt::Tcgen05CommitMulticast)")
        }
        Stmt::CopyTensor { .. } => Some("a tensor-map copy (Stmt::CopyTensor)"),
        Stmt::CopyTensorMulticast { .. } => {
            Some("a multicast tensor-map copy (Stmt::CopyTensorMulticast)")
        }
        Stmt::PrefetchTensor { .. } => Some("a tensor-map prefetch (Stmt::PrefetchTensor)"),
        Stmt::CopyTensorStore { .. } => Some("a tensor-map store (Stmt::CopyTensorStore)"),
        Stmt::GatherTensor { .. } => Some("a four-row tensor-map gather (Stmt::GatherTensor)"),
        Stmt::ScatterTensor { .. } => Some("a four-row tensor-map scatter (Stmt::ScatterTensor)"),
        Stmt::TensorMapReplace { .. } => Some("a tensor-map change (Stmt::TensorMapReplace)"),
        Stmt::TensorMapFence { .. } => Some("a tensor-map fence (Stmt::TensorMapFence)"),
        Stmt::ClusterProxyFence { .. } => Some("a cluster proxy fence (Stmt::ClusterProxyFence)"),
        Stmt::TensorMapCopyFence { .. } => {
            Some("a tensor-map copy and fence (Stmt::TensorMapCopyFence)")
        }
        Stmt::MaskedSync { .. } => Some("a barrier with a member mask (Stmt::MaskedSync)"),
        Stmt::StreamKShare { .. } => Some("a stream-K work share (Stmt::StreamKShare)"),
        Stmt::WorkRequest { .. } => Some("a work request (Stmt::WorkRequest)"),
        Stmt::GridRegisters { .. } => Some("a grid-wide register pool (Stmt::GridRegisters)"),
        Stmt::MaskedCollective { .. } => {
            Some("a collective with a member mask (Stmt::MaskedCollective)")
        }
        Stmt::ActiveMask { .. } => Some("reading the active lane mask (Stmt::ActiveMask)"),
        Stmt::Barrier {
            kind: BarrierKind::ClusterArrive { .. } | BarrierKind::ClusterWait,
            ..
        } => Some("a split cluster barrier (BarrierKind::ClusterArrive, ClusterWait)"),
        Stmt::Collective {
            scope: Scope::Cluster,
            ..
        } => Some("a Cluster collective"),
        Stmt::If { then, els, .. } => {
            nvidia_only_statement(&then.0).or_else(|| nvidia_only_statement(&els.0))
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => nvidia_only_statement(&body.0),
        _ => None,
    })
}

/// The kernel body cut at its top-level `Device` and `Cluster` barriers (a `Cluster` barrier is spelled as a barrier of the
/// whole grid, a valid and stronger schedule since clusters are independent): the runs of statements between them, each a
/// phase of the whole grid. A `Device` barrier anywhere else stays in its run, where `admit_stmts` refuses it.
fn device_segments(body: &[Stmt]) -> Vec<&[Stmt]> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, s) in body.iter().enumerate() {
        if matches!(
            s,
            Stmt::Barrier {
                scope: Scope::Device | Scope::Cluster | Scope::System,
                ..
            }
        ) {
            out.push(&body[start..i]);
            start = i + 1;
        }
    }
    out.push(&body[start..]);
    out
}

/// Whether `b` reaches another block's `Shared` memory through a `Place::ClusterPeer` (ROADMAP U12 slice 1). The blocks
/// then stay resident, one array of the grid per `Shared` allocation, like a launch with a `Device` barrier.
fn reaches_peer(b: &[Stmt]) -> bool {
    let peer = |p: &Place| matches!(p, Place::ClusterPeer { .. });
    b.iter().any(|s| match s {
        Stmt::Load { place, .. } | Stmt::Store { place, .. } | Stmt::AtomicRmw { place, .. } => {
            peer(place)
        }
        Stmt::AtomicCas { place, .. } => peer(place),
        Stmt::If { then, els, .. } => reaches_peer(&then.0) || reaches_peer(&els.0),
        Stmt::For { body, .. } | Stmt::While { body, .. } => reaches_peer(&body.0),
        _ => false,
    })
}

fn admit_alloc(a: &AllocDecl) -> Result<(), LowerError> {
    // a `Constant` allocation is a table: spelled when it has its values, declined by name when it has none
    let table = a.space == MemorySpace::Constant && a.init.is_some();
    if !table && !matches!(a.space, MemorySpace::Shared | MemorySpace::Private) {
        return Err(refuse(format!(
            "allocation `{}` is {:?}; only Shared and Private are spelled",
            a.name, a.space
        )));
    }
    // an alignment on its own is declined by name, never silently ignored (`docs/design-swizzled-allocation.md` section 6); a layout is spelled
    // (the one alignment that is spelled is the one a swizzled `dyn_layout` requires: the serial C does not place memory, and the
    // swizzle changes which element holds a value, not what the value is; the oracle likewise reads no alignment)
    let swizzled = a.dyn_layout.as_ref().is_some_and(|d| d.swizzle().is_some())
        || a.layout.as_ref().is_some_and(|l| l.swizzle.is_some());
    if a.align_bytes.is_some() && !swizzled {
        return Err(refuse(format!(
            "allocation `{}` states an alignment; this emitter places no memory and spells the alignment of a swizzled layout only",
            a.name
        )));
    }
    ctype(a.elem, &format!("allocation `{}`", a.name)).map(|_| ())
}

fn has_barrier_block(b: &[Stmt]) -> bool {
    b.iter().any(contains_barrier)
}

fn has_return(b: &[Stmt]) -> bool {
    b.iter().any(|s| match s {
        Stmt::Return => true,
        Stmt::If { then, els, .. } => has_return(&then.0) || has_return(&els.0),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_return(&body.0),
        _ => false,
    })
}

/// Whether `s` is a barrier or holds one.
fn contains_barrier(s: &Stmt) -> bool {
    match s {
        // a collective is a rendezvous like a barrier: the thread loop ends before it and a new one starts after
        Stmt::Barrier { .. }
        | Stmt::Collective { .. }
        | Stmt::CollectiveTuple { .. }
        | Stmt::Mma { .. }
        | Stmt::MatrixLoad { .. }
        | Stmt::MatrixStore { .. } => true,
        Stmt::If { then, els, .. } => has_barrier_block(&then.0) || has_barrier_block(&els.0),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_barrier_block(&body.0),
        _ => false,
    }
}

/// The statements a launched kernel may hold, given whether it has any barrier.
fn admit_stmts(b: &[Stmt], barriers: bool) -> Result<(), LowerError> {
    for s in b {
        match s {
            Stmt::Barrier {
                kind: BarrierKind::Named { .. } | BarrierKind::NamedArrive { .. },
                ..
            } => {
                return Err(refuse(
                    "a named barrier waits for a subset of the threads, which the serial thread loop cannot spell",
                ));
            }
            Stmt::Barrier { scope, .. } if *scope != Scope::Block => {
                return Err(refuse(format!(
                    "a {scope:?} Barrier; only Block is spelled"
                )));
            }
            Stmt::Return if barriers => {
                return Err(refuse("a Return in a kernel that has a Barrier"));
            }
            Stmt::While { body, .. } if has_barrier_block(&body.0) => {
                return Err(refuse("a While loop that holds a Barrier"));
            }
            Stmt::If { then, els, .. } => {
                admit_stmts(&then.0, barriers)?;
                admit_stmts(&els.0, barriers)?;
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => admit_stmts(&body.0, barriers)?,
            _ => {}
        }
    }
    Ok(())
}

/// The `local` seam: a plain variable in a serial kernel, this thread's array element in a launch.
pub(crate) fn local_c(launch: Option<LaunchInfo>, i: u32) -> Result<Spelling, LowerError> {
    Ok(Spelling::Spelled(if launch.is_some() {
        format!("l{i}[t]")
    } else {
        format!("l{i}")
    }))
}

/// The `exec` seam: an execution id has a meaning only in a launch. `launch` is the kernel's own, the
/// thread loop's variables; `ids` is set in a callee under a launch, whose ids are its arguments.
pub(crate) fn exec_spelling(
    (launch, ids): (Option<LaunchInfo>, Option<LaunchInfo>),
    id: ExecId,
) -> Result<Spelling, LowerError> {
    match (ids, launch) {
        (Some(info), _) => exec_param(info, id),
        (None, Some(info)) => exec_c(info, id).map(Spelling::Spelled),
        (None, None) => Err(refuse("an execution id without a launch shape")),
    }
}

/// The C spelling of an execution id inside a callee, whose thread and block ids are its arguments
/// `ti0..2` and `bi0..2` (the sizes are the entry's launch, constants).
pub(crate) fn exec_param(info: LaunchInfo, id: ExecId) -> Result<Spelling, LowerError> {
    let s = match id {
        ExecId::ThreadIdx(a @ 0..=2) => format!("ti{a}"),
        ExecId::BlockIdx(a @ 0..=2) => format!("bi{a}"),
        ExecId::BlockDim(a @ 0..=2) => format!("{}u", info.block[a as usize]),
        ExecId::GridDim(0..=2) if info.grid_dims.is_some() => {
            return Err(refuse("gridDim in a callee of a grid read from arguments"));
        }
        ExecId::GridDim(a @ 0..=2) => format!("{}u", info.grid[a as usize]),
        other => return Err(refuse(format!("the execution id {other:?}"))),
    };
    Ok(Spelling::Spelled(s))
}

/// The C spelling of an execution id inside a thread run (`t` is the thread's linear index in its block).
pub(crate) fn exec_c(info: LaunchInfo, id: ExecId) -> Result<String, LowerError> {
    let [bx, by, _] = info.block;
    Ok(match id {
        ExecId::ThreadIdx(0) => format!("((unsigned int)(t % {bx}))"),
        ExecId::ThreadIdx(1) => format!("((unsigned int)((t / {bx}) % {by}))"),
        ExecId::ThreadIdx(2) => format!("((unsigned int)(t / {}))", bx * by),
        ExecId::BlockIdx(a @ 0..=2) => format!("((unsigned int)blk{a})"),
        ExecId::BlockDim(a @ 0..=2) => format!("{}u", info.block[a as usize]),
        ExecId::GridDim(a @ 0..=2) if info.grid_dims.is_some() => {
            format!("((unsigned int)gd{a})")
        }
        ExecId::GridDim(a @ 0..=2) => format!("{}u", info.grid[a as usize]),
        ExecId::DeviceRank => "((unsigned int)dev)".to_string(),
        ExecId::DeviceCount => format!("{}u", info.devices),
        other => return Err(refuse(format!("the execution id {other:?}"))),
    })
}

/// Elements of storage for an allocation of `n`: a `Private` array has its own copy per thread of the block.
impl Emitter<'_> {
    fn info_threads(&self) -> u32 {
        LaunchInfo::of(self.k).map_or(1, LaunchInfo::threads)
    }

    /// The launched function body: the local arrays, the scalar parameters, then the blocks.
    pub(crate) fn launched_body(&mut self, info: LaunchInfo) -> Result<(), LowerError> {
        let body = &self.k.body;
        let segments = device_segments(&body.0);
        if segments.len() > 1 || reaches_peer(&body.0) || info.devices > 1 {
            return self.device_body(info, &segments);
        }
        let nt = info.threads();
        self.declare_thread_state(nt)?;
        let bound = |a: usize| {
            if info.grid_dims.is_some() {
                format!("gd{a}")
            } else {
                info.grid[a].to_string()
            }
        };
        if let Some(dims) = info.grid_dims {
            for (a, d) in dims.iter().enumerate() {
                let expr = self.grid_dim_expr(*d)?;
                self.line(&format!("long long gd{a} = {expr};"));
                self.line(&format!("if (gd{a} < 1 || gd{a} > 4294967295LL) return 3;"));
            }
        }
        for d in ["z", "y", "x"] {
            let a = match d {
                "x" => 0,
                "y" => 1,
                _ => 2,
            };
            self.line(&format!(
                "for (long long blk{a} = 0; blk{a} < {}; ++blk{a}) {{",
                bound(a)
            ));
            self.depth += 1;
        }
        self.declare_shared()?;
        let body = &self.k.body;
        self.phases(&body.0)?;
        for _ in 0..3 {
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// The per-thread local arrays, the scalar parameters copied into their locals, and the checks of a dynamic layout, for a
    /// block of `nt` threads.
    fn declare_thread_state(&mut self, nt: u32) -> Result<(), LowerError> {
        for (i, d) in self.k.locals.iter().enumerate() {
            let t = crate::pointer::decl_ctype(d, i)?;
            match crate::pointer::inner_len(d) {
                None => self.line(&format!("{t} l{i}[{nt}];")),
                Some(n) => self.line(&format!("{t} l{i}[{nt}][{n}] = {{{{0}}}};")),
            }
        }
        for (i, p) in self.k.params.iter().enumerate() {
            for (n, ty, local) in scalar_args(i, p) {
                let t = ctype(ty, "a scalar")?;
                self.line(&format!(
                    "for (int t = 0; t < {nt}; ++t) l{local}[t] = ({t}){n};"
                ));
            }
        }
        for (i, a) in self.k.allocs.iter().enumerate() {
            if let Some(d) = &a.dyn_layout {
                for l in crate::dyn_layout::launch_check(self.k, i, a, d)? {
                    self.line(&l);
                }
            }
        }
        Ok(())
    }

    /// The C expression (`long long`) of one extent of a grid read from scalar arguments; a value below 1 is checked by the
    /// caller, so a `CeilDiv` of a non-positive argument is left below 1 rather than rounded up to a block.
    fn grid_dim_expr(&self, d: unpopped::exec::GridDim) -> Result<String, LowerError> {
        use unpopped::exec::GridDim;
        let param = |local: u32| -> Result<String, LowerError> {
            scalar_arg_of_local(self.k, local)
                .ok_or_else(|| refuse("a grid extent names no scalar parameter"))
        };
        Ok(match d {
            GridDim::Static(n) => format!("{n}LL"),
            GridDim::Param(p) => format!("(long long){}", param(p)?),
            GridDim::CeilDiv { param: p, by } => {
                let n = param(p)?;
                format!("((long long){n} >= 1 ? ((long long){n} + {by}LL - 1) / {by}LL : 0LL)")
            }
            _ => return Err(refuse("a grid extent form this emitter does not spell")),
        })
    }

    /// A kernel with `Device` barriers: one pass over all the blocks per phase. Every block's locals and `Shared`
    /// memory live in arrays of the whole grid (`l<i>_all`, `sh<i>_all`) and each block loop points `l<i>` and `sh<i>`
    /// at its own slice, so the thread code is the one a single block uses. Blocks ascend within a phase, as in the
    /// oracle, which runs each block to the barrier before the next starts.
    fn device_body(&mut self, info: LaunchInfo, segments: &[&[Stmt]]) -> Result<(), LowerError> {
        self.declare_grid_storage(info)?;
        self.declare_device_tables(info)?;
        for (si, segment) in segments.iter().enumerate() {
            self.line(&format!(
                "// phase {si}: every block of every device, up to the next Device, Cluster or System barrier"
            ));
            self.open_block_view(info, si == 0)?;
            self.phases(segment)?;
            for _ in 0..3 + usize::from(info.devices > 1) {
                self.depth -= 1;
                self.line("}");
            }
        }
        Ok(())
    }

    /// A launch of several devices receives every device's buffers (`b<i>_d<d>`, with `_shape`, `_stride` and `_base`):
    /// the tables `btab<i>` index them by device, for a `Place::Peer` and for the aliases `b<i>` of the running device.
    fn declare_device_tables(&mut self, info: LaunchInfo) -> Result<(), LowerError> {
        if info.devices < 2 {
            return Ok(());
        }
        let nd = info.devices;
        for (i, p) in self.k.params.iter().enumerate() {
            let ParamKind::Buffer { elem, role, .. } = &p.kind else {
                continue;
            };
            let ptr = crate::base::buffer_ptr(*elem, *role)?;
            let per = |suffix: &str| {
                (0..nd)
                    .map(|d| format!("b{i}_d{d}{suffix}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            self.line(&format!("{ptr} btab{i}[{nd}] = {{{}}};", per("")));
            self.line(&format!(
                "const long long* btab{i}_shape[{nd}] = {{{}}};",
                per("_shape")
            ));
            self.line(&format!(
                "const long long* btab{i}_stride[{nd}] = {{{}}};",
                per("_stride")
            ));
            self.line(&format!(
                "long long btab{i}_base[{nd}] = {{{}}};",
                per("_base")
            ));
        }
        Ok(())
    }

    /// Inside the device loop, name the running device's buffers as a single-device kernel names its own.
    fn alias_device_buffers(&mut self) -> Result<(), LowerError> {
        for (i, p) in self.k.params.iter().enumerate() {
            let ParamKind::Buffer { elem, role, .. } = &p.kind else {
                continue;
            };
            let ptr = crate::base::buffer_ptr(*elem, *role)?;
            self.line(&format!("{ptr} b{i} = btab{i}[dev];"));
            self.line(&format!(
                "const long long* b{i}_shape = btab{i}_shape[dev];"
            ));
            self.line(&format!(
                "const long long* b{i}_stride = btab{i}_stride[dev];"
            ));
            self.line(&format!("long long b{i}_base = btab{i}_base[dev];"));
        }
        Ok(())
    }

    /// The arrays of the whole grid: every block's locals and `Shared` memory.
    fn declare_grid_storage(&mut self, info: LaunchInfo) -> Result<(), LowerError> {
        let nt = info.threads();
        let nb: u32 = info.grid.iter().product::<u32>() * info.devices;
        for (i, d) in self.k.locals.iter().enumerate() {
            let t = crate::pointer::decl_ctype(d, i)?;
            match crate::pointer::inner_len(d) {
                None => self.line(&format!("{t} l{i}_all[{}];", nb * nt)),
                Some(n) => self.line(&format!("{t} l{i}_all[{}][{n}] = {{{{0}}}};", nb * nt)),
            }
        }
        for (i, a) in self.k.allocs.iter().enumerate() {
            let t = ctype(a.elem, "an allocation")?;
            if matches!(a.extent, Extent::Param(_)) {
                // the entry point allocated it, zeroed, one copy per block (`dynamic.rs`)
                self.line(&format!("{t} *sh{i}_all = sh{i}_dyn;"));
                continue;
            }
            let len = len_expr(self.k, a, nt)?;
            self.line(&format!("{t} sh{i}_all[{nb} * {len}] = {{0}};"));
        }
        Ok(())
    }

    /// Open the three block loops of a phase and point `l<i>` and `sh<i>` at the block's slices; the first phase also
    /// copies the scalar parameters into the locals.
    fn open_block_view(&mut self, info: LaunchInfo, first: bool) -> Result<(), LowerError> {
        let nt = info.threads();
        if info.devices > 1 {
            self.line(&format!(
                "for (long long dev = 0; dev < {}; ++dev) {{",
                info.devices
            ));
            self.depth += 1;
            self.alias_device_buffers()?;
        }
        for a in [2usize, 1, 0] {
            self.line(&format!(
                "for (long long blk{a} = 0; blk{a} < {}; ++blk{a}) {{",
                info.grid[a]
            ));
            self.depth += 1;
        }
        let [gx, gy, gz] = info.grid;
        let first_of_device = if info.devices > 1 {
            format!("dev * {} + ", gx * gy * gz)
        } else {
            String::new()
        };
        self.line(&format!(
            "const long long bl = {first_of_device}(blk2 * {gy} + blk1) * {gx} + blk0; (void)bl;"
        ));
        for (i, d) in self.k.locals.iter().enumerate() {
            let t = crate::pointer::decl_ctype(d, i)?;
            match crate::pointer::inner_len(d) {
                None => self.line(&format!("{t} *l{i} = &l{i}_all[bl * {nt}];")),
                Some(n) => self.line(&format!("{t} (*l{i})[{n}] = &l{i}_all[bl * {nt}];")),
            }
        }
        self.view_shared_of_block()?;
        if first {
            for (i, p) in self.k.params.iter().enumerate() {
                for (n, ty, local) in scalar_args(i, p) {
                    let t = ctype(ty, "a scalar")?;
                    self.line(&format!(
                        "for (int t = 0; t < {nt}; ++t) l{local}[t] = ({t}){n};"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Point `sh<i>` at this block's slice of `sh<i>_all`.
    fn view_shared_of_block(&mut self) -> Result<(), LowerError> {
        for (i, a) in self.k.allocs.iter().enumerate() {
            let n = extent_expr(self.k, a)?;
            let t = ctype(a.elem, "an allocation")?;
            let len = len_expr(self.k, a, self.info_threads())?;
            self.line(&format!("{t} *sh{i} = &sh{i}_all[bl * {len}];"));
            if self.module.is_some() {
                self.line(&format!(
                    "const long long ash{i}[1] = {{{n}}}; const long long ast{i}[1] = {{1}};"
                ));
            }
        }
        Ok(())
    }

    fn declare_shared(&mut self) -> Result<(), LowerError> {
        for (i, a) in self.k.allocs.iter().enumerate() {
            let n = extent_expr(self.k, a)?;
            let t = ctype(a.elem, "an allocation")?;
            let len = len_expr(self.k, a, self.info_threads())?;
            if matches!(a.extent, Extent::Param(_)) {
                // one block's copy, zeroed for every block as a static array's initializer would
                self.line(&format!("{t} *sh{i} = sh{i}_dyn;"));
                self.line(&format!(
                    "for (long long z = 0; z < {len}; ++z) sh{i}[z] = 0;"
                ));
            } else if let Some(values) = &a.init {
                // an initial table (U40/U66): the bit patterns in an unsigned array of the element's width, copied into the block's
                // array (a `Private` one into every thread's slice), so a float's NaN payload and an integer's sign are the checker's
                let w = crate::dyn_layout::width_of(a.elem)?;
                let ut = match w {
                    1 => "unsigned char",
                    2 => "unsigned short",
                    4 => "unsigned int",
                    _ => "unsigned long long",
                };
                let mask = if w == 8 {
                    u128::from(u64::MAX)
                } else {
                    (1u128 << (8 * w)) - 1
                };
                let lits: Vec<String> = values
                    .iter()
                    .map(|v| format!("{}ull", (*v as u128) & mask))
                    .collect();
                self.line(&format!(
                    "static const {ut} init{i}[{}] = {{{}}};",
                    values.len(),
                    lits.join(", ")
                ));
                self.line(&format!("{t} sh{i}[{len}];"));
                if a.space == MemorySpace::Private {
                    self.line(&format!(
                        "for (int z = 0; z < {}; ++z) memcpy(&sh{i}[(long long)z * {n}], init{i}, sizeof init{i});",
                        self.info_threads()
                    ));
                } else {
                    self.line(&format!("memcpy(sh{i}, init{i}, sizeof init{i});"));
                }
            } else {
                self.line(&format!("{t} sh{i}[{len}] = {{0}};"));
            }
            if self.module.is_some() {
                // the shape and stride a callee's buffer parameter is bound to when the array is passed
                self.line(&format!(
                    "const long long ash{i}[1] = {{{n}}}; const long long ast{i}[1] = {{1}};"
                ));
            }
        }
        Ok(())
    }

    /// Block-level statements: barrier-free runs become thread loops, a barrier ends one, and a
    /// construct holding a barrier is spelled once around its own phases.
    fn phases(&mut self, stmts: &[Stmt]) -> Result<(), LowerError> {
        let mut run: Vec<&Stmt> = Vec::new();
        for s in stmts {
            if !contains_barrier(s) {
                run.push(s);
                continue;
            }
            self.flush_run(&mut run)?;
            match s {
                Stmt::Barrier { .. } => self.line("// barrier: the thread loop ends here"),
                Stmt::Collective { .. } => self.collective(s)?,
                Stmt::CollectiveTuple { .. } => self.collective_tuple(s)?,
                Stmt::Mma { .. } => self.mma(s)?,
                Stmt::MatrixLoad { .. } => self.matrix_load(s)?,
                Stmt::MatrixStore { .. } => self.matrix_store(s)?,
                Stmt::If { cond, then, els } => self.block_if(cond, then, els)?,
                Stmt::For {
                    local,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => self.block_for(*local, [start, end, step], body)?,
                _ => {
                    return Err(refuse(
                        "a statement holding a Barrier this emitter cannot split",
                    ));
                }
            }
        }
        self.flush_run(&mut run)
    }

    /// Spell the pending barrier-free statements as one loop over the block's threads.
    fn flush_run(&mut self, run: &mut Vec<&Stmt>) -> Result<(), LowerError> {
        if run.is_empty() {
            return Ok(());
        }
        let nt = self.launch.expect("a launched emitter").threads();
        self.line(&format!("for (int t = 0; t < {nt}; ++t) {{"));
        self.depth += 1;
        self.thread_loops = 0;
        for s in run.drain(..) {
            self.stmt(s)?;
        }
        self.depth -= 1;
        if has_return(&self.k.body.0) {
            // Only a kernel without a barrier may hold a Return, so there is exactly one run and one label.
            self.line("thread_end: ;");
        }
        self.line("}");
        Ok(())
    }

    /// An `If` whose condition `check_kernel` proved uniform: read at thread 0.
    fn block_if(
        &mut self,
        cond: &ScalarExpr,
        then: &unpopped::kernel::Block,
        els: &unpopped::kernel::Block,
    ) -> Result<(), LowerError> {
        let c = self.expr(cond)?;
        self.line("{");
        self.depth += 1;
        self.line("const int t = 0;");
        self.line(&format!("if (({c}) != 0) {{"));
        self.depth += 1;
        self.phases(&then.0)?;
        self.depth -= 1;
        self.line("} else {");
        self.depth += 1;
        self.phases(&els.0)?;
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// A counted `For` holding a barrier: bounds at thread 0, the counter copied to every thread.
    fn block_for(
        &mut self,
        local: u32,
        [start, end, step]: [&ScalarExpr; 3],
        body: &unpopped::kernel::Block,
    ) -> Result<(), LowerError> {
        let nt = self.launch.expect("a launched emitter").threads();
        let t = self.local_ctype(local)?;
        let n = self.fresh;
        self.fresh += 1;
        let (s, e, st) = (self.expr(start)?, self.expr(end)?, self.expr(step)?);
        self.line("{");
        self.depth += 1;
        self.line("const int t = 0;");
        self.line(&format!(
            "long long s{n} = (long long)({s}), e{n} = (long long)({e}), t{n} = (long long)({st});"
        ));
        self.line(&format!("if (t{n} == 0) return 2;"));
        self.line(&format!(
            "for (long long k{n} = s{n}; t{n} > 0 ? k{n} < e{n} : k{n} > e{n}; k{n} += t{n}) {{"
        ));
        self.depth += 1;
        self.line(&format!(
            "for (int tt = 0; tt < {nt}; ++tt) l{local}[tt] = ({t})k{n};"
        ));
        self.phases(&body.0)?;
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// An allocation as the four C arguments of a callee's buffer parameter, with the one-dimensional shape
    /// and stride it declares: the block's `Shared` array, or the calling thread's slice of a `Private` one.
    pub(crate) fn alloc_actual(&self, a: u32) -> Result<String, LowerError> {
        let decl = &self.k.allocs[a as usize];
        let base = if decl.space == MemorySpace::Private {
            let extent = extent_expr(self.k, decl)?;
            format!("sh{a} + (long long)t * {extent}")
        } else {
            format!("sh{a}")
        };
        Ok(format!("{base}, ash{a}, ast{a}, 0LL"))
    }

    /// The address of a `Shared` allocation element, bounds checked like a buffer access.
    pub(crate) fn alloc_address(&mut self, place: &Place) -> Result<String, LowerError> {
        if let Place::ClusterPeer {
            alloc,
            block,
            index,
        } = place
        {
            return self.peer_address(*alloc, (block, index));
        }
        if let Place::Peer {
            buffer,
            device,
            coords,
        } = place
        {
            return self.device_peer_address(*buffer, (device, coords));
        }
        if matches!(place, Place::Raw { .. } | Place::AllocRaw { .. }) {
            // the C ABI passes a buffer's base, shape and strides but not its storage length, so the byte-range trap of a raw
            // access cannot be emitted yet (ROADMAP U9c slice 3)
            return Err(refuse(
                "a Place::Raw or Place::AllocRaw (a byte-offset access; the C ABI carries no storage length to bound it)",
            ));
        }
        let Place::Alloc { alloc, index } = place else {
            return Err(refuse("an address this emitter does not spell"));
        };
        if self.launch.is_none() {
            return Err(refuse("a Place::Alloc without a launch shape"));
        }
        let decl = &self.k.allocs[*alloc as usize];
        let extent = extent_expr(self.k, decl)?;
        let private = decl.space == MemorySpace::Private;
        let n = self.fresh;
        self.fresh += 1;
        let v = self.expr(index)?;
        self.line(&format!(
            "long long o{n} = (long long)({v}); if (o{n} < 0 || o{n} >= {extent}) return 1;"
        ));
        let laid = match (&decl.dyn_layout, &decl.layout) {
            (Some(d), _) => Some(d.clone()),
            (None, Some(l)) => Some(crate::dyn_layout::static_as_dyn(l)?),
            (None, None) => None,
        };
        if let Some(d) = &laid {
            // the launch-time check (or, for a static layout, `check_kernel`) proved the layout injective and inside the extent, so
            // the physical offset needs no check
            for l in crate::dyn_layout::offset_lines(
                self.k,
                d,
                decl.elem,
                (&format!("o{n}"), &format!("lq{n}"), &format!("po{n}")),
            )? {
                self.line(&l);
            }
            // a Private array is one slice of `extent` elements per thread of the block, as the identity spelling below
            return Ok(if private {
                format!("sh{alloc}[(long long)t * {extent} + po{n}]")
            } else {
                format!("sh{alloc}[po{n}]")
            });
        }
        // a Private array is one slice of `extent` elements per thread of the block
        Ok(if private {
            format!("sh{alloc}[(long long)t * {extent} + o{n}]")
        } else {
            format!("sh{alloc}[o{n}]")
        })
    }

    /// The address of element `index` of `Shared` allocation `alloc` in the block of this block's cluster with rank
    /// `block` (`x` fastest, as `%cluster_ctarank`): the block is found from this block's cluster origin, and its array
    /// is a slice of the grid's (`sh<alloc>_all`, which a kernel reaching a peer keeps resident). A rank or an index out
    /// of range returns status 1, as every bounds check here does.
    fn peer_address(
        &mut self,
        alloc: u32,
        (block, index): (&ScalarExpr, &ScalarExpr),
    ) -> Result<String, LowerError> {
        let Some(info) = self.k.launch else {
            return Err(refuse("a Place::ClusterPeer without a launch shape"));
        };
        let Some([cx, cy, cz]) = info.cluster else {
            return Err(refuse("a Place::ClusterPeer without cluster dimensions"));
        };
        let [gx, gy, gz] = info.grid;
        let first_of_device = if info.devices > 1 {
            format!("dev * {} + ", gx * gy * gz)
        } else {
            String::new()
        };
        let decl = &self.k.allocs[alloc as usize];
        let extent = extent_expr(self.k, decl)?;
        let n = self.fresh;
        self.fresh += 1;
        let (r, i) = (self.expr(block)?, self.expr(index)?);
        let size = u64::from(cx) * u64::from(cy) * u64::from(cz);
        self.line(&format!(
            "long long pr{n} = (long long)({r}); if (pr{n} < 0 || pr{n} >= {size}) return 1;"
        ));
        self.line(&format!(
            "long long pb{n} = {first_of_device}((blk2 / {cz} * {cz} + pr{n} / {}) * {gy} + (blk1 / {cy} * {cy} + (pr{n} / {cx}) % {cy})) * {gx} + (blk0 / {cx} * {cx} + pr{n} % {cx});",
            u64::from(cx) * u64::from(cy)
        ));
        self.line(&format!(
            "long long o{n} = (long long)({i}); if (o{n} < 0 || o{n} >= {extent}) return 1;"
        ));
        Ok(format!("sh{alloc}_all[pb{n} * {extent} + o{n}]"))
    }

    /// The address of the element at `coords` of the copy of buffer `buffer` that device `device` holds (a
    /// `Place::Peer`): looked up in the tables of every device's buffers, with the shape and strides of that device's
    /// copy. A device or a coordinate out of range returns status 1, as every bounds check here does.
    fn device_peer_address(
        &mut self,
        buffer: u32,
        (device, coords): (&ScalarExpr, &[ScalarExpr]),
    ) -> Result<String, LowerError> {
        let info = self.peer_info(buffer, "a Place::Peer")?;
        let n = self.fresh;
        self.fresh += 1;
        let d = self.expr(device)?;
        self.line(&format!(
            "long long pd{n} = (long long)({d}); if (pd{n} < 0 || pd{n} >= {}) return 1;",
            info.devices
        ));
        self.btab_address(buffer, &format!("pd{n}"), (coords, n))
    }

    /// The launch of `buffer`'s kernel, once it is known that a launch of several devices holds `buffer` as a byte-addressable
    /// buffer on each (`what` names the place in the refusals).
    pub(crate) fn peer_info(&self, buffer: u32, what: &str) -> Result<LaunchInfo, LowerError> {
        let Some(info) = LaunchInfo::of(self.k) else {
            return Err(refuse(format!("{what} without a launch shape")));
        };
        if info.devices < 2 {
            return Err(refuse(format!("{what} in a launch of one device")));
        }
        match &self.k.params[buffer as usize].kind {
            ParamKind::Buffer { elem, .. } if !unpopped::types::is_subbyte_int(*elem) => Ok(info),
            _ => Err(refuse(format!(
                "{what} on a sub-byte or non-buffer parameter"
            ))),
        }
    }

    /// The element at `coords` of the copy of `buffer` that the device named by the C expression `pd` holds, after the
    /// statements that bounds-check the coordinates against that copy's shape. `n` numbers the offset variable.
    pub(crate) fn btab_address(
        &mut self,
        buffer: u32,
        pd: &str,
        (coords, n): (&[ScalarExpr], u32),
    ) -> Result<String, LowerError> {
        self.line(&format!("long long o{n} = btab{buffer}_base[{pd}];"));
        for (a, c) in coords.iter().enumerate() {
            let v = self.expr(c)?;
            self.line(&format!(
                "{{ long long c = (long long)({v}); if (c < 0 || c >= btab{buffer}_shape[{pd}][{a}]) return 1; o{n} += c * btab{buffer}_stride[{pd}][{a}]; }}"
            ));
        }
        Ok(format!("btab{buffer}[{pd}][o{n}]"))
    }

    /// `multimem.st`: a `Store` on a `Place::Multicast` writes the value to the element of every device's copy.
    pub(crate) fn multicast_store(
        &mut self,
        place: &Place,
        value: &ScalarExpr,
    ) -> Result<(), LowerError> {
        let Place::Multicast { buffer, coords } = place else {
            unreachable!("multicast_store is called for a Place::Multicast");
        };
        let info = self.peer_info(*buffer, "a Place::Multicast")?;
        let t = ctype(self.place_elem(place)?, "a multicast element")?;
        let v = self.value_expr(value)?;
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} mv{n} = ({t})({v});"));
        self.line(&format!(
            "for (long long md{n} = 0; md{n} < {}; ++md{n}) {{",
            info.devices
        ));
        self.depth += 1;
        let at = self.btab_address(*buffer, &format!("md{n}"), (coords, n))?;
        self.line(&format!("{at} = mv{n};"));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `multimem.red`: an `AtomicRmw` on a `Place::Multicast` combines the value into the element of every device's copy
    /// (the checker admits no `old`).
    fn multicast_red(
        &mut self,
        op: AtomicOp,
        place: &Place,
        value: &ScalarExpr,
    ) -> Result<(), LowerError> {
        let Place::Multicast { buffer, coords } = place else {
            unreachable!("multicast_red is called for a Place::Multicast");
        };
        let info = self.peer_info(*buffer, "a Place::Multicast")?;
        let elem = self.place_elem(place)?;
        let t = ctype(elem, "a multicast element")?;
        let v = self.value_expr(value)?;
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} a{n} = ({t})({v});"));
        self.line(&format!(
            "for (long long md{n} = 0; md{n} < {}; ++md{n}) {{",
            info.devices
        ));
        self.depth += 1;
        let at = self.btab_address(*buffer, &format!("md{n}"), (coords, n))?;
        let new = atomic_new(op, elem, &at, &format!("a{n}"))?;
        self.line(&format!("{at} = ({t})({new});"));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// An `AtomicRmw` as a plain read-modify-write: serial, hence atomic. `old` receives the value read.
    pub(crate) fn atomic_rmw(&mut self, s: &Stmt) -> Result<(), LowerError> {
        let Stmt::AtomicRmw {
            op,
            place,
            value,
            old,
            ..
        } = s
        else {
            unreachable!("atomic_rmw is called for an AtomicRmw");
        };
        if self.launch.is_none() {
            return Err(refuse("an AtomicRmw without a launch shape"));
        }
        if self.is_packed_value(value) {
            return self.atomic_pair(*op, place, value, *old);
        }
        if matches!(place, Place::Multicast { .. }) {
            return self.multicast_red(*op, place, value);
        }
        let elem = self.place_elem(place)?;
        let t = ctype(elem, "an atomic element")?;
        let (at, v) = (self.address(place)?, self.value_expr(value)?);
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} a{n} = ({t})({v}); {t} o{n}v = {at};"));
        let new = atomic_new(*op, elem, &format!("o{n}v"), &format!("a{n}"))?;
        self.line(&format!("{at} = ({t})({new});"));
        self.bind_old(*old, n)?;
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `multimem.ld_reduce`: a `MulticastLoadReduce` folds the element of every device's copy, in device order, with the
    /// op of the statement, then binds the result. A 16-bit float element is not spelled by this emitter at all.
    pub(crate) fn multicast_load_reduce(&mut self, s: &Stmt) -> Result<(), LowerError> {
        let Stmt::MulticastLoadReduce {
            local,
            place: place @ Place::Multicast { buffer, coords },
            op,
            ..
        } = s
        else {
            return Err(refuse(
                "a MulticastLoadReduce on a place that is not multicast",
            ));
        };
        let info = self.peer_info(*buffer, "a Place::Multicast")?;
        let elem = self.place_elem(place)?;
        let t = ctype(elem, "a multicast element")?;
        if crate::narrow::is_narrow(elem) {
            return self.multicast_load_reduce_narrow(s, elem);
        }
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} r{n}v = 0;"));
        self.line(&format!(
            "for (long long md{n} = 0; md{n} < {}; ++md{n}) {{",
            info.devices
        ));
        self.depth += 1;
        let at = self.btab_address(*buffer, &format!("md{n}"), (coords, n))?;
        self.line(&format!("{t} x{n} = {at};"));
        let new = atomic_new(*op, elem, &format!("r{n}v"), &format!("x{n}"))?;
        self.line(&format!("r{n}v = md{n} == 0 ? x{n} : ({t})({new});"));
        self.depth -= 1;
        self.line("}");
        let r = self.local_ref(*local);
        let lt = self.local_ctype(*local)?;
        self.line(&format!("{r} = ({lt})r{n}v;"));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `multimem.ld_reduce` on `F16` or `Bf16`: every device's pattern is decoded to `float`, combined there (the
    /// oracle accumulates in `f32` and rounds to the element once; a NaN operand of `Min`/`Max` is unspecified), and the
    /// result encoded once.
    fn multicast_load_reduce_narrow(
        &mut self,
        s: &Stmt,
        elem: ElementKind,
    ) -> Result<(), LowerError> {
        let Stmt::MulticastLoadReduce {
            local,
            place: Place::Multicast { buffer, coords },
            op,
            ..
        } = s
        else {
            unreachable!("called for a multicast MulticastLoadReduce");
        };
        let info = self.peer_info(*buffer, "a Place::Multicast")?;
        let (Some(dec), Some(enc)) = (crate::narrow::load_fn(elem), crate::narrow::store_fn(elem))
        else {
            unreachable!("a narrow element has a codec");
        };
        let combine = |acc: &str, x: &str| match op {
            AtomicOp::Add => Ok(format!("{acc} + {x}")),
            AtomicOp::Min => Ok(format!("fminf({acc}, {x})")),
            AtomicOp::Max => Ok(format!("fmaxf({acc}, {x})")),
            other => Err(refuse(format!("the combine {other:?} on {elem:?}"))),
        };
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("float r{n}v = 0.0f;"));
        self.line(&format!(
            "for (long long md{n} = 0; md{n} < {}; ++md{n}) {{",
            info.devices
        ));
        self.depth += 1;
        let at = self.btab_address(*buffer, &format!("md{n}"), (coords, n))?;
        self.line(&format!("float x{n} = {dec}({at});"));
        let new = combine(&format!("r{n}v"), &format!("x{n}"))?;
        self.line(&format!("r{n}v = md{n} == 0 ? x{n} : ({new});"));
        self.depth -= 1;
        self.line("}");
        let r = self.local_ref(*local);
        self.line(&format!("{r} = {enc}(r{n}v);"));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// An `AtomicCas` as a plain compare and store: serial, hence atomic. `old` receives the value found.
    pub(crate) fn atomic_cas(&mut self, s: &Stmt) -> Result<(), LowerError> {
        let Stmt::AtomicCas {
            place,
            expected,
            desired,
            old,
            ..
        } = s
        else {
            unreachable!("atomic_cas is called for an AtomicCas");
        };
        if self.launch.is_none() {
            return Err(refuse("an AtomicCas without a launch shape"));
        }
        let elem = self.place_elem(place)?;
        let t = ctype(elem, "an atomic element")?;
        let (at, e, d) = (
            self.address(place)?,
            self.expr(expected)?,
            self.expr(desired)?,
        );
        let n = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!(
            "{t} e{n} = ({t})({e}); {t} d{n} = ({t})({d}); {t} o{n}v = {at};"
        ));
        self.line(&format!("if (o{n}v == e{n}) {at} = d{n};"));
        self.bind_old(*old, n)?;
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// `local = o{n}v;` when the statement asked for the value it found.
    fn bind_old(&mut self, old: Option<u32>, n: u32) -> Result<(), LowerError> {
        if let Some(local) = old {
            let r = self.local_ref(local);
            let lt = self.local_ctype(local)?;
            self.line(&format!("{r} = ({lt})o{n}v;"));
        }
        Ok(())
    }

    pub(crate) fn place_elem(&self, place: &Place) -> Result<ElementKind, LowerError> {
        match place {
            Place::Logical { buffer, .. }
            | Place::Peer { buffer, .. }
            | Place::Multicast { buffer, .. } => match &self.k.params[*buffer as usize].kind {
                ParamKind::Buffer { elem, .. } => Ok(*elem),
                _ => Err(refuse("an atomic on a parameter that is not a buffer")),
            },
            Place::Alloc { alloc, .. } | Place::ClusterPeer { alloc, .. } => {
                Ok(self.k.allocs[*alloc as usize].elem)
            }
            _ => Err(refuse("a place this emitter does not spell")),
        }
    }
}

/// The new element value `old (op) v` in C, both operands already of the element type.
pub(crate) fn atomic_new(
    op: AtomicOp,
    t: ElementKind,
    old: &str,
    v: &str,
) -> Result<String, LowerError> {
    if let (Some(dec), Some(enc)) = (crate::narrow::load_fn(t), crate::narrow::store_fn(t)) {
        // a narrow float is its bit pattern: decode both, add in `float`, round once (the oracle adds exactly, rounds once)
        return match op {
            AtomicOp::Add => Ok(format!("{enc}({dec}({old}) + {dec}({v}))")),
            AtomicOp::Exchange => Ok(v.to_string()),
            other => Err(refuse(format!("the atomic combine {other:?} on {t:?}"))),
        };
    }
    let float = matches!(t, ElementKind::F32 | ElementKind::F64);
    let u = match t {
        ElementKind::I32 | ElementKind::U32 => "unsigned int",
        _ => "unsigned long long",
    };
    Ok(match (op, float) {
        (AtomicOp::Add, true) => format!("{old} + {v}"),
        (AtomicOp::Add, false) => format!("({u}){old} + ({u}){v}"),
        (AtomicOp::Max, false) => format!("{old} > {v} ? {old} : {v}"),
        (AtomicOp::Min, false) => format!("{old} < {v} ? {old} : {v}"),
        (AtomicOp::And, false) => format!("{old} & {v}"),
        (AtomicOp::Or, false) => format!("{old} | {v}"),
        (AtomicOp::Xor, false) => format!("{old} ^ {v}"),
        (AtomicOp::Exchange, _) => v.to_string(),
        (AtomicOp::Inc, false) => format!("({u}){old} >= ({u}){v} ? 0u : ({u}){old} + 1u"),
        (AtomicOp::Dec, false) => {
            format!("({u}){old} == 0u || ({u}){old} > ({u}){v} ? ({u}){v} : ({u}){old} - 1u")
        }
        (other, _) => return Err(refuse(format!("the atomic combine {other:?} on {t:?}"))),
    })
}
