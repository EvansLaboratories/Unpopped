// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The per-thread driver** (`docs/u3-row4-scopes-and-memory-spaces.md` section 5): [`run_launch`]
//! runs every thread of a launched [`KernelFn`], block by block, in plain Rust.
//!
//! Within a block the threads run in **lockstep phases between barriers**. Each thread is a
//! resumable evaluation (`kernel_resume`, private); a phase runs every runnable thread until it
//! reaches a `Barrier` or finishes. When every thread of the barrier's scope (the block, or the
//! subgroup) is waiting at the same barrier statement, they all advance. A thread that finishes
//! while peers wait for it, or threads waiting at different barriers with none releasable, is
//! [`KernelTrap::BarrierMismatch`].
//!
//! The memory rules (`kernel_mem`, private):
//!
//! * **Shared memory is not zero-filled.** A read of an element no thread stored is
//!   [`KernelTrap::UninitializedShared`]; a zero would hide the missing-barrier bug the memory
//!   space exists to catch. (`Private` is the same per thread: `UninitializedPrivate`.)
//! * **Two accesses to one element, at least one a write, with no barrier ordering them, are
//!   [`KernelTrap::DataRace`]**, for global buffers (accesses by different blocks are never
//!   ordered) and for shared memory. A barrier orders what came before it against what comes
//!   after, for the threads of its scope.
//! * An index outside an allocation is [`KernelTrap::AllocOutOfBounds`].
//!
//! `Constant` allocations have no initializer in [`AllocDecl`], so reading one is
//! [`KernelTrap::Unsupported`] here, by name.
//!
//! # The oracle limit on forward progress between blocks
//!
//! The oracle is a deterministic sequential interpreter: **blocks run one after another in index order, each to its end or to a
//! `Device` barrier** (with a `Device` barrier every block is resident and the barrier is a rendezvous of the whole grid).
//! Hardware runs resident blocks concurrently, so a block that spins on a flag a LATER block sets completes there and cannot
//! complete here. What the oracle reports for it depends on how the spin reads the flag:
//!
//! * a spin through an acquire-class atomic, with blocks still to run, is [`KernelTrap::CrossBlockWait`] (the wait detector keys
//!   on the launch's `acquired` edge);
//! * a **`Relaxed`** spin takes no acquire edge, so the same kernel shows [`KernelTrap::StepLimit`] after the step limit instead;
//! * a spin on an EARLIER block's write is fine (that block already ran), as is any wait through a `Device` barrier.
//!
//! Neither trap says the kernel is wrong: it says this interpreter cannot interleave blocks. A kernel that needs forward progress
//! between blocks without a `Device` barrier (a decoupled look-back scan, a persistent-block work queue, a stream-K fix-up wait)
//! runs under [`run_launch_scheduled`] (ROADMAP U76), which keeps every block resident and interleaves them at atomics and
//! fences, deterministically seeded. The sequential order stays the default.

use std::ops::Range;

use super::kernel_collective::{Contribution, TupleContribution, results, tuple_results};
use super::kernel_eval::{KernelArg, KernelTrap, Machine, STEP_LIMIT, check_restrict_bindings};
use super::kernel_launch_grid::{LaunchArg, Launched, MAX_LAUNCHES};
use super::kernel_matrix::{
    MatrixContribution, PendingStore, StoreContribution, assemble, distribute,
};
use super::kernel_mem::{AllocMem, AsyncQueue, BlockMem, Log, Peers, ThreadCtx, cluster_of};
use super::kernel_mma::{MmaContribution, compute};
use super::kernel_resume::LaneFactContribution;
use super::kernel_resume::{Frame, Stop, initial_stack};
use super::kernel_sched::{Seeded, Watch};
use super::kernel_sync::Edges;
use super::kernel_wgmma::{WgmmaContribution, compute as wgmma_compute};
use super::{Val, load_val};
use crate::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, Scope};
use crate::ir::ScalarExpr;
use crate::kernel::{
    KernelFn, LaneRelation, LaunchStream, MemoryOrder, Module, check_kernel, check_module,
};

/// Run every thread of `k`'s launch on `args` (one per parameter), choosing the smallest subgroup
/// size the launch allows.
///
/// # Errors
///
/// A [`KernelTrap`].
pub fn run_launch(k: &KernelFn, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    run_launch_with_subgroup(k, args, None)
}

/// [`run_launch`] with an explicit subgroup size, which must lie in the launch's range.
///
/// # Errors
///
/// A [`KernelTrap`]; [`KernelTrap::ArgMismatch`] when `subgroup` is outside the launch's range.
pub fn run_launch_with_subgroup(
    k: &KernelFn,
    args: &mut [KernelArg],
    subgroup: Option<u32>,
) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    launch_checked(k, None, args, (subgroup, STEP_LIMIT, Leniency::default()))
}

/// [`run_launch`] with every block resident (ROADMAP U76, `docs/design-resident-block-scheduler.md`): after each atomic
/// or fence the oracle may switch to another block, chosen by a generator seeded with `seed`. The same seed gives the
/// same interleaving. A block may therefore wait for a flag a later block sets, which [`run_launch`] cannot run. This is
/// a randomised search over interleavings, not an exhaustive one. A wait with no producer ends at
/// [`KernelTrap::NoProgress`] once the launch's state stops changing; a spin that keeps changing state (a retry counter)
/// ends at [`KernelTrap::StepLimit`], after `max_steps` statements of one thread.
///
/// # Errors
///
/// A [`KernelTrap`].
pub fn run_launch_scheduled(
    k: &KernelFn,
    args: &mut [KernelArg],
    seed: u64,
    max_steps: u64,
) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    let mut sched = Some(Seeded::new(seed));
    launch_scheduled(
        k,
        None,
        args,
        (None, max_steps, Leniency::default()),
        &mut sched,
    )
}

/// What [`run_launch_lenient`] tolerates that [`run_launch`] refuses. Both are things real kernels do on purpose and hardware
/// shrugs off; the strict default stays the default because each one could also hide a missing barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Leniency {
    /// Every `Shared` element starts as a stored zero, so a read of one no thread stored is `0` rather than
    /// [`KernelTrap::UninitializedShared`]. For a kernel that reads unwritten shared slots and masks the result afterwards, as
    /// FlashInfer's paged decode does for the tokens past a request's length (a predicated `cp.async` that does not fill, then
    /// `s = in_range ? s : -INF`).
    pub zero_shared: bool,
    /// A `Shared` store of the value the element already holds is not a [`KernelTrap::DataRace`] with another thread's unordered
    /// store of it. For the idiom where every thread of a row stores the same replicated value (FlashInfer's `sync_state`
    /// writes `smem_md[(tz * BDY + ty) * 2] = st.m` from all 16 `tx` threads). A store of a *different* value still races, and
    /// so does a read racing a store.
    pub same_value_writes: bool,
    /// Every `Shared` element starts as a stored **non-zero** byte pattern derived from this seed (byte `i` is
    /// `1 + (37 * i + seed) % 58`, so every byte is in `1..=58` and any half, `f32` or `u64` read from it is finite). Takes
    /// precedence over `zero_shared`. Run a kernel once with zeros and once with a pattern and compare: if the output differs,
    /// it depends on slots the kernel never filled, and `zero_shared` was hiding that.
    pub shared_pattern: Option<u8>,
    /// Evaluate every floating-point **operation** at its own type, rounding after each one, instead of the default of rounding once
    /// per **statement** at `f64` (ROADMAP U45; `docs/ir-numerics-qualifiers.md` 6b). A cancellation such as `(1 + 2^-11)*(1 + 2^-11) - 1`
    /// is `2^-24`-sensitive: the default oracle (and a fused kernel) keeps the exact product, an unfused `f32` kernel rounds it first and
    /// gets a different value. With this on the oracle is the reference for the unfused result, so an emitter's bit-exact test (a
    /// NoContraction proof, the directed-rounding work of U43) can discriminate. `Fma` stays one rounding. **Not a tolerance and not on
    /// by default: every other test is written against the default.**
    pub per_op_rounding: bool,
}

impl Leniency {
    /// Nothing tolerated: the same as [`run_launch`].
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            zero_shared: false,
            same_value_writes: false,
            shared_pattern: None,
            per_op_rounding: false,
        }
    }

    /// With per-operation rounding on (ROADMAP U45, see [`Leniency::per_op_rounding`]).
    #[must_use]
    pub const fn with_per_op_rounding(mut self) -> Self {
        self.per_op_rounding = true;
        self
    }

    /// With `zero_shared` on.
    #[must_use]
    pub const fn with_zero_shared(mut self) -> Self {
        self.zero_shared = true;
        self
    }

    /// With `same_value_writes` on.
    #[must_use]
    pub const fn with_same_value_writes(mut self) -> Self {
        self.same_value_writes = true;
        self
    }

    /// With the non-zero shared pattern of `seed` (see [`Leniency::shared_pattern`]).
    #[must_use]
    pub const fn with_shared_pattern(mut self, seed: u8) -> Self {
        self.shared_pattern = Some(seed);
        self
    }

    /// Both allowances on (zeroed shared, same-value writes).
    #[must_use]
    pub const fn all() -> Self {
        Self {
            zero_shared: true,
            same_value_writes: true,
            shared_pattern: None,
            per_op_rounding: false,
        }
    }
}

/// [`run_launch`] with the [`Leniency`] given. Every other check and trap is unchanged.
///
/// # Errors
///
/// A [`KernelTrap`].
pub fn run_launch_lenient(
    k: &KernelFn,
    args: &mut [KernelArg],
    leniency: Leniency,
) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    launch_checked(k, None, args, (None, STEP_LIMIT, leniency))
}

/// [`run_launch`] with a lower statement limit per thread than [`STEP_LIMIT`]: a kernel that waits on a block that has
/// not run yet reaches [`KernelTrap::StepLimit`] (or [`KernelTrap::CrossBlockWait`]) after `max_steps` statements
/// instead of ten million. The limit bounds the interpreter, not the language.
///
/// # Errors
///
/// A [`KernelTrap`].
pub fn run_launch_with_limit(
    k: &KernelFn,
    args: &mut [KernelArg],
    max_steps: u64,
) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    launch_checked(k, None, args, (None, max_steps, Leniency::default()))
}

/// [`run_launch`] for function `entry` of a [`Module`]: a thread may `Call` the module's plain functions
/// (`docs/options-u3-calls.md`, slice M4a). The module is checked by `check_module` first.
///
/// # Errors
///
/// A [`KernelTrap`]; `Malformed` if the module does not check.
pub fn run_launch_module(m: &Module, entry: u32, args: &mut [KernelArg]) -> Result<(), KernelTrap> {
    check_module(m, entry).map_err(KernelTrap::Malformed)?;
    super::kernel_call::refuse_unflushable_modes(m)?;
    let hoisted = crate::kernel_extern_pure::hoist_extern_pure(m).map_err(KernelTrap::Malformed)?;
    let m = hoisted.as_ref();
    launch_checked(
        &m.fns[entry as usize],
        Some((m, entry)),
        args,
        (None, STEP_LIMIT, Leniency::default()),
    )
}

/// Run a launch that spans several devices (`LaunchShape::devices`, ROADMAP U12 slice 2): `devices[d]` holds device `d`'s
/// arguments, one per parameter, so every device has its own copy of each buffer. The grids of all devices run under one
/// schedule (devices in order, the blocks of each in order), so a cross-device access is checked like a cross-block one:
/// ordered by a `System`-scope barrier or release/acquire pair, or a data race. The oracle runs one block to its end
/// before the next, so a block that waits on a flag a later device sets is a [`KernelTrap::CrossBlockWait`].
///
/// # Errors
///
/// A [`KernelTrap`]; [`KernelTrap::ArgMismatch`] when `devices` is not one argument vector per device of the launch.
pub fn run_launch_devices(k: &KernelFn, devices: &mut [Vec<KernelArg>]) -> Result<(), KernelTrap> {
    check_kernel(k).map_err(KernelTrap::Malformed)?;
    let resolved = k.resolve_aggregates();
    let k = &*resolved;
    let Some(launch) = k.launch else {
        return Err(KernelTrap::ArgMismatch(
            "run_launch_devices needs a kernel with a launch shape",
        ));
    };
    let np = k.params.len();
    if devices.len() != launch.devices as usize || devices.iter().any(|d| d.len() != np) {
        return Err(KernelTrap::ArgMismatch(
            "one argument vector per device, one argument per parameter",
        ));
    }
    let mut flat: Vec<KernelArg> = devices.iter_mut().flat_map(|d| d.drain(..)).collect();
    let r = launch_checked(k, None, &mut flat, (None, STEP_LIMIT, Leniency::default()));
    let mut rest = flat.into_iter();
    for d in devices.iter_mut() {
        d.extend(rest.by_ref().take(np));
    }
    r
}

/// Run a checked launched kernel; `module` is the module its calls resolve in and the entry's index.
fn launch_checked(
    k: &KernelFn,
    module: Option<(&Module, u32)>,
    args: &mut [KernelArg],
    options: (Option<u32>, u64, Leniency),
) -> Result<(), KernelTrap> {
    launch_scheduled(k, module, args, options, &mut None)
}

/// [`launch_checked`] with the blocks in index order (`sched` is `None`) or interleaved by it.
fn launch_scheduled(
    k: &KernelFn,
    module: Option<(&Module, u32)>,
    args: &mut [KernelArg],
    options: (Option<u32>, u64, Leniency),
    sched: &mut Option<Seeded>,
) -> Result<(), KernelTrap> {
    launch_logged(k, module, args, options, (sched, &mut Log::new()))
}

/// How the blocks are ordered (`None`: by index) and the global access log of a [`launch_logged`].
pub(super) type Interleaving<'a> = (&'a mut Option<Seeded>, &'a mut Log);

/// [`launch_scheduled`] with the launch's global access log in `log`: what it holds on entry is what a prerequisite grid
/// did (`kernel_pdl`), and on a completed run it holds this grid's accesses too.
pub(super) fn launch_logged(
    k: &KernelFn,
    module: Option<(&Module, u32)>,
    args: &mut [KernelArg],
    options: (Option<u32>, u64, Leniency),
    io: Interleaving<'_>,
) -> Result<(), KernelTrap> {
    let (sched, log) = io;
    let (subgroup, limit, lenient) = options;
    let (launch, np) = launch_of(k, args.len())?;
    check_restrict_bindings(k, args)?;
    // a `dyn_layout` is bound here, from the first device's arguments, to the static layout the rest of the run uses
    let bound;
    let k = if k.allocs.iter().any(|a| a.dyn_layout.is_some()) {
        bound = bind_dyn_layouts(k, &args[..np])?;
        &bound
    } else {
        k
    };
    let launch = resolve_launch(k, &args[..np], launch)?;
    let sg = pick_subgroup(&launch, subgroup)?;
    let lens = k
        .allocs
        .iter()
        .map(|a| alloc_len(k, &args[..np], a))
        .collect::<Result<Vec<_>, _>>()?;
    let runs: Vec<BlockRun<'_>> = block_places(&launch, np)
        .into_iter()
        .map(|(idx, lin, place)| BlockRun {
            k,
            module,
            launch,
            lens: &lens,
            sg,
            idx,
            lin,
            limit,
            lenient,
            yields: sched.is_some(),
            place,
        })
        .collect();
    let mut grid = Resident::new(&runs, &launch);
    grid.global = std::mem::take(log);
    let launched = grid.finish(args, sched)?;
    *log = std::mem::take(&mut grid.global);
    run_launched(module, args, launched, (limit, lenient))
}

/// The launch shape of a launched kernel given `given` arguments, and the number of its parameters. A multi-device launch
/// lays the devices' arguments end to end: device `d` owns `args[d * np..][..np]`.
fn launch_of(k: &KernelFn, given: usize) -> Result<(LaunchShape, usize), KernelTrap> {
    let Some(launch) = k.launch else {
        return Err(KernelTrap::ArgMismatch(
            "run_launch needs a kernel with a launch shape",
        ));
    };
    let np = k.params.len();
    if given != np * launch.devices as usize {
        return Err(KernelTrap::ArgMismatch(
            "one argument per parameter, for every device of the launch",
        ));
    }
    Ok((launch, np))
}

/// The clusters of one device (one when the launch has no clusters).
fn clusters_per_device(launch: &LaunchShape) -> u32 {
    launch.cluster.map_or(1, |c| {
        (0..3).map(|a| launch.grid[a] / c[a]).product::<u32>()
    })
}

/// Every block of the launch in run order, devices end to end: its grid index, its index in the launch and its place.
fn block_places(launch: &LaunchShape, np: usize) -> Vec<([u32; 3], u32, DevicePlace)> {
    let [x, y, z] = launch.grid;
    let per_device = x * y * z;
    let clusters_per = clusters_per_device(launch);
    let mut places = Vec::new();
    for dev in 0..launch.devices {
        for n in 0..per_device {
            let idx = [n % x, n / x % y, n / (x * y)];
            let place = DevicePlace {
                device: dev,
                block_base: dev * per_device,
                cluster: dev * clusters_per + cluster_of(launch, idx),
                stride: np,
            };
            places.push((idx, dev * per_device + n, place));
        }
    }
    places
}

/// Every block of a launch, resident: its threads, its memory and where it stopped.
struct Resident<'a, 'r> {
    runs: &'r [BlockRun<'a>],
    states: Vec<BlockState<'r>>,
    /// Every block's memory, apart from its threads, so a block can reach a peer's `Shared` arrays.
    mems: Vec<BlockMem>,
    stops: Vec<Option<BlockStop>>,
    clusters: Vec<u32>,
    per_device: usize,
    global: Log,
    /// Each device's `Global` scratch allocations.
    scratch: Vec<Vec<Option<AllocMem>>>,
    edges: Edges,
    watch: Watch,
}

impl<'a, 'r> Resident<'a, 'r> {
    fn new(runs: &'r [BlockRun<'a>], launch: &LaunchShape) -> Self {
        let mut edges = Edges::default();
        edges.cluster_epoch = vec![0; (clusters_per_device(launch) * launch.devices) as usize];
        edges.dev_epoch = vec![0; launch.devices as usize];
        Self {
            runs,
            states: runs.iter().map(start_block).collect(),
            mems: runs.iter().map(start_mem).collect(),
            stops: vec![None; runs.len()],
            clusters: runs.iter().map(|b| b.place.cluster).collect(),
            per_device: (launch.grid[0] * launch.grid[1] * launch.grid[2]) as usize,
            global: Log::new(),
            scratch: (0..launch.devices)
                .map(|_| instances(runs[0].k, runs[0].lens, MemorySpace::Global))
                .collect(),
            edges,
            watch: Watch::default(),
        }
    }

    /// Run every block to its end, passing the grid-wide barriers, and return the grids the threads launched.
    fn finish(
        &mut self,
        args: &mut [KernelArg],
        sched: &mut Option<Seeded>,
    ) -> Result<Vec<Launched>, KernelTrap> {
        loop {
            self.round(args, sched)?;
            let Some(go) = release_devices(&self.stops, &self.clusters, self.per_device)? else {
                return Ok(std::mem::take(&mut self.edges.launched));
            };
            self.wake(&go);
        }
    }

    /// Run the blocks until each has stopped. In order (`sched` is `None`), each goes to its end or to a `Device`
    /// barrier: with no device barrier this is one block after another; with one, every block is resident and the
    /// barrier is a rendezvous of the whole grid. Under a seeded scheduler a block that yields stays unstopped and is
    /// picked again.
    fn round(
        &mut self,
        args: &mut [KernelArg],
        sched: &mut Option<Seeded>,
    ) -> Result<(), KernelTrap> {
        let mut next = 0;
        loop {
            let i = match sched {
                Some(s) => match s.pick(&self.stops) {
                    Some(i) => i,
                    None => return Ok(()),
                },
                None => {
                    while next < self.stops.len() && self.stops[next].is_some() {
                        next += 1;
                    }
                    if next == self.stops.len() {
                        return Ok(());
                    }
                    next
                }
            };
            self.step(i, args, sched.is_some())?;
        }
    }

    /// Advance block `i` to where it next stops or yields.
    fn step(
        &mut self,
        i: usize,
        args: &mut [KernelArg],
        interleaved: bool,
    ) -> Result<(), KernelTrap> {
        let (b, st) = (&self.runs[i], &mut self.states[i]);
        let (before, rest) = self.mems.split_at_mut(i);
        let (own, after) = rest.split_first_mut().expect("block i has memory");
        let peers = Peers { before, after };
        let at = (st, own, peers);
        let scratch = &mut self.scratch[b.place.device as usize];
        let wide = (&mut self.global, scratch.as_mut_slice());
        self.stops[i] = match advance(b, at, args, wide, &mut self.edges) {
            // a runaway after an acquire, with blocks still to run, is a wait on one of them
            Err(KernelTrap::StepLimit)
                if !interleaved && self.edges.acquired && i + 1 < self.runs.len() =>
            {
                return Err(KernelTrap::CrossBlockWait);
            }
            r => match r? {
                BlockStop::Yield => None,
                stop => Some(stop),
            },
        };
        if interleaved && self.stops[i].is_none() {
            return self.check_progress(i, args);
        }
        Ok(())
    }

    /// Block `i` yielded: trap if the launch can no longer change.
    fn check_progress(&mut self, i: usize, args: &[KernelArg]) -> Result<(), KernelTrap> {
        let running: Vec<bool> = self.stops.iter().map(Option::is_none).collect();
        let (states, mems, scratch) = (&self.states, &self.mems, &self.scratch);
        if !self
            .watch
            .stuck(i, &running, || snapshot(args, states, mems, scratch))
        {
            return Ok(());
        }
        let blocks = self.runs.iter().zip(&running).filter(|(_, r)| **r);
        Err(KernelTrap::NoProgress {
            blocks: blocks.map(|(b, _)| b.lin).collect(),
        })
    }

    /// Pass the barriers `go` releases and set the blocks waiting at them running again.
    fn wake(&mut self, go: &Go) {
        self.edges.sys_epoch += u32::from(go.system);
        for d in &go.devices {
            self.edges.dev_epoch[*d as usize] += 1;
        }
        for id in &go.clusters {
            self.edges.cluster_epoch[*id as usize] += 1;
        }
        let mut passed = Vec::new();
        let blocks = self.states.iter_mut().zip(self.stops.iter_mut());
        for (i, ((st, stop), cluster)) in blocks.zip(&self.clusters).enumerate() {
            let device = (i / self.per_device) as u32;
            if !(go.system || go.devices.contains(&device) || go.clusters.contains(cluster)) {
                continue;
            }
            *stop = None;
            for t in &mut st.threads {
                t.status = Status::Runnable;
                passed.push(thread_id(&self.runs[i], t.lin));
            }
        }
        self.edges.share_prior(passed);
    }
}

/// Run the grids a finished grid launched: the `Null` and fire-and-forget ones in launch order, then the tail ones. Each
/// runs to its end, with everything it launched, before the next (`kernel_launch_grid`).
fn run_launched(
    module: Option<(&Module, u32)>,
    args: &mut [KernelArg],
    mut launched: Vec<Launched>,
    (limit, lenient): (u64, Leniency),
) -> Result<(), KernelTrap> {
    // a stable sort: launch order is kept within each of the two groups
    launched.sort_by_key(|l| l.stream == LaunchStream::Tail);
    for l in launched {
        let Some((m, _)) = module else {
            return Err(KernelTrap::Unsupported(
                "a LaunchGrid outside run_launch_module",
            ));
        };
        let mut child = m.fns[l.callee as usize].clone();
        child.launch = Some(LaunchShape::new(l.block, l.grid));
        // the parent's buffers are moved into the child's arguments for its run and moved back
        let mut moved = Vec::new();
        let mut child_args = Vec::with_capacity(l.args.len());
        for (at, a) in l.args.into_iter().enumerate() {
            child_args.push(match a {
                LaunchArg::Value(v) => v,
                LaunchArg::Buffer(i) => {
                    moved.push((at, i));
                    std::mem::replace(&mut args[i], KernelArg::Int(0))
                }
            });
        }
        let ran = launch_checked(
            &child,
            Some((m, l.callee)),
            &mut child_args,
            (None, limit, lenient),
        );
        for (at, i) in moved {
            args[i] = std::mem::replace(&mut child_args[at], KernelArg::Int(0));
        }
        ran?;
    }
    Ok(())
}

/// Everything a thread can read, rendered for comparison: the arguments, every `Shared` and `Private` array, and each
/// thread's locals and status. Step counts and access logs are left out, since they grow while nothing happens.
fn snapshot(
    args: &[KernelArg],
    states: &[BlockState<'_>],
    mems: &[BlockMem],
    scratch: &[Vec<Option<AllocMem>>],
) -> String {
    let mut out = format!("{args:?}");
    for device in scratch {
        push_arrays(&mut out, device);
    }
    for mem in mems {
        push_arrays(&mut out, &mem.shared);
    }
    for t in states.iter().flat_map(|s| &s.threads) {
        out += &format!("{:?}{:?}{:?}", t.status, t.locals, t.ptr_arrays);
        push_arrays(&mut out, &t.private);
    }
    out
}

fn push_arrays(out: &mut String, arrays: &[Option<AllocMem>]) {
    for a in arrays {
        match a {
            Some(a) => *out += &format!("{:?}{:?}", a.bytes, a.init),
            None => out.push('-'),
        }
    }
}

/// What may go on in a launch of several devices once every block has stopped: every block of the launch (a `System`
/// barrier), the blocks of these devices (a `Device` barrier), and the blocks of these clusters (a `Cluster` barrier).
#[derive(Debug, Default, PartialEq, Eq)]
struct Go {
    system: bool,
    devices: Vec<u32>,
    clusters: Vec<u32>,
}

/// [`grid_release`] per device, after the `System` barrier: `None` when every block finished. A `System` barrier needs
/// every block of every device at it; the devices otherwise release independently, as the clusters of one device do,
/// and a device that finished strands none of the others (`per_device` blocks each, devices end to end).
fn release_devices(
    stops: &[Option<BlockStop>],
    clusters: &[u32],
    per_device: usize,
) -> Result<Option<Go>, KernelTrap> {
    let stop = |i: usize| stops[i].expect("every block has stopped");
    if (0..stops.len()).all(|i| stop(i) == BlockStop::Done) {
        return Ok(None);
    }
    let on_system = |i: usize| {
        matches!(
            stop(i),
            BlockStop::Wait {
                scope: Scope::System,
                ..
            }
        )
    };
    if (0..stops.len()).any(on_system) {
        return if (0..stops.len()).all(|i| stop(i) == stop(0)) {
            Ok(Some(Go {
                system: true,
                ..Go::default()
            }))
        } else {
            Err(KernelTrap::BarrierMismatch)
        };
    }
    let mut go = Go::default();
    for (d, (s, c)) in stops
        .chunks(per_device)
        .zip(clusters.chunks(per_device))
        .enumerate()
    {
        match grid_release(s, c)? {
            Released::Finished => {}
            Released::Grid => go.devices.push(d as u32),
            Released::Clusters(ids) => go.clusters.extend(ids),
        }
    }
    Ok(Some(go))
}

/// What the blocks that have all stopped may do next.
#[derive(Debug, PartialEq, Eq)]
enum Released {
    /// Every block finished.
    Finished,
    /// Every block waits at one `Device` barrier.
    Grid,
    /// These clusters (by id) have every block at one `Cluster` barrier; the others are finished.
    Clusters(Vec<u32>),
}

/// What may go on once every block has stopped (`clusters[i]` is the cluster of block `i`). A `Device` barrier needs
/// every block of the grid at it; a `Cluster` barrier needs every block of its cluster at it, and clusters are
/// independent, so a finished cluster does not strand another. A block that finished while others of its group wait, or
/// blocks of a group waiting at different barriers, can never be released.
fn grid_release(stops: &[Option<BlockStop>], clusters: &[u32]) -> Result<Released, KernelTrap> {
    let stop = |i: usize| stops[i].expect("every block has stopped");
    if (0..stops.len()).all(|i| stop(i) == BlockStop::Done) {
        return Ok(Released::Finished);
    }
    let on_device = |i: usize| {
        matches!(
            stop(i),
            BlockStop::Wait {
                scope: Scope::Device,
                ..
            }
        )
    };
    if (0..stops.len()).any(on_device) {
        // a finished block among the waiting ones differs from them, so one comparison covers both strandings
        return if (0..stops.len()).all(|i| stop(i) == stop(0)) {
            Ok(Released::Grid)
        } else {
            Err(KernelTrap::BarrierMismatch)
        };
    }
    let mut ids: Vec<u32> = clusters.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let mut go = Vec::new();
    for c in ids {
        let members: Vec<usize> = (0..stops.len()).filter(|&i| clusters[i] == c).collect();
        let first = stop(members[0]);
        if members.iter().any(|&i| stop(i) != first) {
            return Err(KernelTrap::BarrierMismatch);
        }
        if first != BlockStop::Done {
            go.push(c);
        }
    }
    Ok(Released::Clusters(go))
}

/// The launch with its grid made concrete: a grid read from scalar arguments (`LaunchShape::grid_dims`, ROADMAP U22) is
/// resolved from `args` (device 0's, the same on every device), so the rest of the run sees a static grid.
fn resolve_launch(
    k: &KernelFn,
    args: &[KernelArg],
    mut launch: LaunchShape,
) -> Result<LaunchShape, KernelTrap> {
    if launch.grid_dims.is_none() {
        return Ok(launch);
    }
    let value = |local: u32| {
        let (at, field, _) = k.argument_of_local(local)?;
        int_argument(args.get(at)?, field)
    };
    let grid = launch.resolve_grid(value).ok_or(KernelTrap::ArgMismatch(
        "a grid extent needs a positive integer argument that fits a u32",
    ))?;
    launch.grid = grid;
    launch.grid_dims = None;
    Ok(launch)
}

fn pick_subgroup(launch: &LaunchShape, want: Option<u32>) -> Result<u32, KernelTrap> {
    let Some(range) = launch.subgroup else {
        return Ok(want.unwrap_or(1).max(1));
    };
    let size = want.unwrap_or(range.min);
    if size < range.min || size > range.max {
        return Err(KernelTrap::ArgMismatch(
            "subgroup size outside the launch's range",
        ));
    }
    Ok(size)
}

/// The integer `arg` carries: itself, or field `field` of a struct argument (`None` for anything else).
fn int_argument(arg: &KernelArg, field: Option<usize>) -> Option<i128> {
    match (arg, field) {
        (KernelArg::Int(v), None) => Some(*v),
        (KernelArg::Struct(vals), Some(j)) => match vals.get(j) {
            Some(KernelArg::Int(v)) => Some(*v),
            _ => None,
        },
        _ => None,
    }
}

/// `k` with every `dyn_layout` replaced by the static layout it binds to under `args` (`docs/design-dynamic-layout.md` section 3):
/// every parameter takes its integer argument, the bound layout's size must equal the extent, and the enumerating checker of
/// `check_kernel` runs on it (range and injectivity), so a violation traps before the first statement and nothing is checked twice.
fn bind_dyn_layouts(k: &KernelFn, args: &[KernelArg]) -> Result<KernelFn, KernelTrap> {
    let mut out = k.clone();
    for (i, a) in k.allocs.iter().enumerate() {
        let Some(d) = &a.dyn_layout else { continue };
        let alloc = i as u32;
        let bad = |why: &'static str| KernelTrap::DynLayout { alloc, why };
        let values = d
            .params()
            .into_iter()
            .map(|local| {
                k.argument_of_local(local)
                    .and_then(|(p, f, _)| int_argument(&args[p], f))
                    .and_then(|v| i64::try_from(v).ok())
                    .map(|v| (local, v))
                    .ok_or(bad("a parameter of the layout has no integer argument"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layout = d.bind(&values).map_err(|_| {
            bad("a bound leaf is not a valid shape (positive) or stride (non-negative)")
        })?;
        let n = u32::try_from(alloc_len(k, args, a)?)
            .map_err(|_| bad("the allocation's extent does not fit a 32-bit count"))?;
        if layout.size() != i64::from(n) {
            return Err(bad(
                "the bound layout's size must equal the allocation's extent",
            ));
        }
        crate::kernel_check::check_layout_offsets(&layout, n).map_err(bad)?;
        let mut laid = crate::exec::AllocLayout::new(layout);
        if let Some(sw) = d.swizzle() {
            // the period must divide the bound extent, or a swizzled offset could leave it (the static rule, on the value)
            let width = u32::try_from(crate::types::elem_size(a.elem)).unwrap_or(0);
            let in_elems = sw
                .in_elements(width)
                .map_err(|_| bad("the swizzle base is below the element width"))?;
            let period =
                1u64 << (in_elems.base() + in_elems.shift().unsigned_abs() + in_elems.bits());
            if u64::from(n) % period != 0 {
                return Err(bad(
                    "the swizzle period does not divide the extent, so a swizzled offset could leave it",
                ));
            }
            laid = laid.with_swizzle(sw);
        }
        out.allocs[i].layout = Some(laid);
        out.allocs[i].dyn_layout = None;
    }
    Ok(out)
}

/// The element count of `a`, resolving a dynamic extent from its scalar argument.
fn alloc_len(k: &KernelFn, args: &[KernelArg], a: &AllocDecl) -> Result<usize, KernelTrap> {
    let bad = KernelTrap::ArgMismatch("a dynamic extent needs a positive integer argument");
    let n = match a.extent {
        Extent::Static(n) => i128::from(n),
        Extent::Param(local) => match k
            .argument_of_local(local)
            .and_then(|(i, f, _)| int_argument(&args[i], f))
        {
            Some(v) => v,
            None => return Err(bad),
        },
    };
    usize::try_from(n).ok().filter(|n| *n > 0).ok_or(bad)
}

/// Fresh instances of every allocation in `space` (and `None` for the others).
fn instances(k: &KernelFn, lens: &[usize], space: MemorySpace) -> Vec<Option<AllocMem>> {
    k.allocs
        .iter()
        .zip(lens)
        .map(|(a, &n)| {
            // tensor memory is one instance per block, stored beside `Shared`
            let here = a.space == space
                || (space == MemorySpace::Shared
                    && matches!(a.space, MemorySpace::Tensor | MemorySpace::Constant))
                || (space == MemorySpace::Private && a.space.is_tile());
            here.then(|| AllocMem::from_init(a.elem, n, a.init.as_deref()))
        })
        .collect()
}

/// What one block run needs besides memory.
struct BlockRun<'a> {
    k: &'a KernelFn,
    /// The module a `Call` resolves in, and the entry's index in it.
    module: Option<(&'a Module, u32)>,
    launch: LaunchShape,
    lens: &'a [usize],
    sg: u32,
    idx: [u32; 3],
    /// The block's index in the launch, devices end to end.
    lin: u32,
    limit: u64,
    /// Whether threads stop at atomics and fences for the launch scheduler.
    yields: bool,
    /// What the launch tolerates (`run_launch_lenient`).
    lenient: Leniency,
    place: DevicePlace,
}

/// Where a block sits in a multi-device launch.
#[derive(Clone, Copy)]
struct DevicePlace {
    device: u32,
    /// The index of the device's first block.
    block_base: u32,
    /// The launch-wide id of the block's cluster.
    cluster: u32,
    /// The arguments each device owns.
    stride: usize,
}

/// Where a thread is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status {
    Runnable,
    Waiting {
        scope: Scope,
        at: usize,
    },
    /// Stopped at a schedule point; runnable when its block is next picked.
    Yielded,
    /// Blocked at a named barrier until the phase it arrived in has opened.
    NamedWait {
        id: u32,
        phase: u32,
    },
    /// Blocked at a `Stmt::MbarWait` until the barrier's phase of that parity has completed.
    MbarWait {
        alloc: u32,
        index: usize,
        parity: u32,
    },
    Done,
}

/// One thread between phases.
struct ThreadRun<'a> {
    idx: [u32; 3],
    lin: u32,
    stack: Vec<Frame<'a>>,
    locals: Vec<Option<Val>>,
    ptr_arrays: super::kernel_ptr::PtrArrays,
    private: Vec<Option<AllocMem>>,
    /// Its `CopyAsync` copies that have not landed.
    asyncq: AsyncQueue,
    /// The global elements it wrote through the generic proxy that no `ProxyFence` over `Global` of its own has followed.
    unfenced_global: Vec<(u32, usize)>,
    /// The `Shared` elements its open and committed `wgmma` operations are still reading.
    wg_reads_open: Vec<(u32, usize)>,
    wg_reads: std::collections::VecDeque<Vec<(u32, usize)>>,
    wg_fence: super::kernel_mem::WgFence,
    /// The `Shared` elements its `Tcgen05Mma` operations read that no `Tcgen05Commit` of its has covered.
    tc_reads: Vec<(u32, usize)>,
    steps: u64,
    weak_failed: Vec<usize>,
    started: bool,
    status: Status,
    /// The function the thread is in (the entry unless it is inside a call) and its buffer map.
    fn_idx: u32,
    bufmap: Vec<usize>,
    /// What the thread contributed to the collective it waits at, until the rendezvous completes.
    contrib: Option<Contribution>,
    /// What the thread handed over to the `Stmt::Mma` it waits at.
    mma: Option<Box<MmaContribution>>,
    /// What the thread handed over to the `Stmt::Wgmma` it waits at.
    wgmma: Option<Box<WgmmaContribution>>,
    /// The `D` fragments (allocation, values) of this thread's wgmma operations not yet committed, then the committed
    /// groups still in flight, oldest first.
    wg_open: Vec<(u32, Vec<Val>)>,
    wg_groups: std::collections::VecDeque<Vec<(u32, Vec<Val>)>>,
    /// What the thread handed over to the `Stmt::MatrixLoad` it waits at.
    matrix: Option<Box<MatrixContribution>>,
    /// What the thread handed over to the `Stmt::MatrixStore` it waits at.
    matrix_store: Option<Box<StoreContribution>>,
    /// `Shared` writes a completed matrix store left for this thread, performed when it next runs.
    pending: Vec<PendingStore>,
    /// What the thread contributed to the tuple collective it waits at.
    tuple: Option<Box<TupleContribution>>,
    /// What the thread contributed to the `Stmt::LaneFact` it waits at.
    fact: Option<LaneFactContribution>,
    /// The named barrier that opened while the thread waited at it: the acquire it owes before it runs on.
    named_acq: Option<(u32, u32)>,
}

/// One block between `Device` barriers: its threads and its memory.
struct BlockState<'a> {
    threads: Vec<ThreadRun<'a>>,
}

/// Where a block stopped: it finished, or all its threads wait at the `Device` or `Cluster` barrier `at`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlockStop {
    Done,
    Wait {
        scope: Scope,
        at: usize,
    },
    /// A thread stopped at a schedule point: the block has more to do.
    Yield,
}

/// A block's memory at the start: its `Shared` arrays, an empty access log and no barrier released.
fn start_mem(b: &BlockRun<'_>) -> BlockMem {
    let [bx, by, bz] = b.launch.block;
    BlockMem {
        shared: instances(b.k, b.lens, MemorySpace::Shared)
            .into_iter()
            .map(|m| {
                m.map(|mut m| {
                    if let Some(seed) = b.lenient.shared_pattern {
                        for (i, byte) in m.bytes.iter_mut().enumerate() {
                            *byte = 1 + ((37 * i as u64 + u64::from(seed)) % 58) as u8;
                        }
                        m.init.fill(true);
                    } else if b.lenient.zero_shared {
                        m.init.fill(true);
                    }
                    m
                })
            })
            .collect(),
        log: Log::new(),
        ptr_shared: Default::default(),
        block_epoch: 0,
        sub_epoch: vec![0; (bx * by * bz).div_ceil(b.sg) as usize],
        mbar: Default::default(),
        bulk_reads: Default::default(),
        named: Default::default(),
        same_value_writes: b.lenient.same_value_writes,
        per_op_rounding: b.lenient.per_op_rounding,
        tmem: Default::default(),
    }
}

fn start_block<'a>(b: &BlockRun<'a>) -> BlockState<'a> {
    let [bx, by, bz] = b.launch.block;
    let n = bx * by * bz;
    let threads: Vec<ThreadRun<'_>> = (0..n)
        .map(|lin| ThreadRun {
            idx: [lin % bx, (lin / bx) % by, lin / (bx * by)],
            lin,
            stack: Vec::new(),
            locals: vec![None; b.k.locals.len()],
            ptr_arrays: super::kernel_ptr::frame_arrays(b.k),
            private: instances(b.k, b.lens, MemorySpace::Private),
            asyncq: AsyncQueue::default(),
            unfenced_global: Vec::new(),
            wg_reads_open: Vec::new(),
            wg_reads: std::collections::VecDeque::new(),
            wg_fence: Default::default(),
            tc_reads: Vec::new(),
            steps: 0,
            weak_failed: Vec::new(),
            started: false,
            status: Status::Runnable,
            fn_idx: b.module.map_or(0, |(_, e)| e),
            bufmap: Vec::new(),
            contrib: None,
            mma: None,
            matrix: None,
            matrix_store: None,
            pending: Vec::new(),
            tuple: None,
            fact: None,
            wgmma: None,
            wg_open: Vec::new(),
            wg_groups: std::collections::VecDeque::new(),
            named_acq: None,
        })
        .collect();
    BlockState { threads }
}

/// A yielded thread goes back to the scheduler (and wakes the waiters its yield may have unblocked). Whether any yielded.
fn requeue_yielded(threads: &mut [ThreadRun<'_>], own: &mut BlockMem) -> bool {
    let mut yielded = false;
    for t in threads.iter_mut() {
        if t.status == Status::Yielded {
            t.status = Status::Runnable;
            yielded = true;
        }
    }
    if yielded {
        wake_mbar_waiters(threads, own);
        wake_named_waiters(threads, own);
    }
    yielded
}

/// [`release`], where a barrier no group can pass while a thread waits on an mbarrier or a named barrier is a deadlock.
fn release_or_deadlock(
    b: &BlockRun<'_>,
    threads: &mut [ThreadRun<'_>],
    own: &mut BlockMem,
) -> Result<(), KernelTrap> {
    let blocked = threads
        .iter()
        .any(|t| matches!(t.status, Status::MbarWait { .. } | Status::NamedWait { .. }));
    match release(b, threads, own) {
        Err(KernelTrap::BarrierMismatch) if blocked => Err(KernelTrap::MbarrierDeadlock),
        r => r,
    }
}

/// Run a block until it finishes or all its threads wait at one `Device` barrier.
fn advance<'a>(
    b: &BlockRun<'a>,
    (st, own, peers): (&mut BlockState<'a>, &mut BlockMem, Peers<'_>),
    args: &mut [KernelArg],
    (global, scratch): (&mut Log, &mut [Option<AllocMem>]),
    edges: &mut Edges,
) -> Result<BlockStop, KernelTrap> {
    loop {
        for t in st
            .threads
            .iter_mut()
            .filter(|t| t.status == Status::Runnable)
        {
            let peers = Peers {
                before: &mut *peers.before,
                after: &mut *peers.after,
            };
            let against = PhaseMem {
                mem: &mut *own,
                peers,
                global: &mut *global,
                scratch: &mut *scratch,
                edges: &mut *edges,
            };
            run_phase(b, t, against, args)?;
        }
        // a yielded thread goes back to the scheduler before any barrier of the block is judged
        if requeue_yielded(&mut st.threads, own) {
            return Ok(BlockStop::Yield);
        }
        if st.threads.iter().all(|t| t.status == Status::Done) {
            own.tmem.check_released()?;
            return Ok(BlockStop::Done);
        }
        if wake_mbar_waiters(&mut st.threads, own) | wake_named_waiters(&mut st.threads, own) {
            continue;
        }
        // a thread that stopped only to have a wgmma commit or wait applied is runnable again
        if st.threads.iter().any(|t| t.status == Status::Runnable) {
            continue;
        }
        if let Some((scope, at)) = at_grid_barrier(&st.threads) {
            return Ok(BlockStop::Wait { scope, at });
        }
        let before = (own.block_epoch, own.sub_epoch.clone());
        release_or_deadlock(b, &mut st.threads, own)?;
        share_grid_dep(b, st.threads.len() as u32, before, own, edges);
    }
}

/// The identity `kernel_sync` knows thread `lin` of block `b` by.
fn thread_id(b: &BlockRun<'_>, lin: u32) -> (u32, u32, u32, u32, u32) {
    (b.lin, lin, lin / b.sg, b.place.cluster, b.place.device)
}

/// After the block or subgroup barriers that raised an epoch of `own` past `before`: if one member of a released group
/// has seen the prerequisite grid complete, every member has.
fn share_grid_dep(
    b: &BlockRun<'_>,
    total: u32,
    (block, subs): (u32, Vec<u32>),
    own: &BlockMem,
    edges: &mut Edges,
) {
    let groups: Vec<Range<u32>> = if own.block_epoch != block {
        std::iter::once(0..total).collect()
    } else {
        let raised = subs.iter().zip(&own.sub_epoch).enumerate();
        raised
            .filter(|(_, (was, now))| was != now)
            .map(|(s, _)| group_of(b, Scope::Subgroup, s as u32 * b.sg, total))
            .collect()
    };
    for group in groups {
        edges.share_prior(group.map(|lin| thread_id(b, lin)).collect());
    }
}

/// Make runnable every thread blocked at a `Stmt::MbarWait` whose phase has completed; whether any was.
fn wake_mbar_waiters(threads: &mut [ThreadRun<'_>], mem: &BlockMem) -> bool {
    let mut woke = false;
    for t in threads {
        let Status::MbarWait {
            alloc,
            index,
            parity,
        } = t.status
        else {
            continue;
        };
        if mem
            .mbar
            .get(&(alloc, index))
            .is_some_and(|s| s.complete(parity))
        {
            t.status = Status::Runnable;
            woke = true;
        }
    }
    woke
}

/// Make runnable every thread blocked at a named barrier whose phase has opened (each owes an acquire on it); whether any was.
fn wake_named_waiters(threads: &mut [ThreadRun<'_>], mem: &BlockMem) -> bool {
    let mut woke = false;
    for t in threads {
        let Status::NamedWait { id, phase } = t.status else {
            continue;
        };
        if mem.named.get(&id).is_some_and(|s| s.opened_after(phase)) {
            t.status = Status::Runnable;
            t.named_acq = Some((id, phase));
            woke = true;
        }
    }
    woke
}

/// The `Device` or `Cluster` barrier every thread of the block waits at, if they all wait at the same one.
fn at_grid_barrier(threads: &[ThreadRun<'_>]) -> Option<(Scope, usize)> {
    let Status::Waiting { scope, at } = threads.first()?.status else {
        return None;
    };
    if !matches!(scope, Scope::Device | Scope::Cluster | Scope::System) {
        return None;
    }
    threads
        .iter()
        .all(|t| t.status == Status::Waiting { scope, at })
        .then_some((scope, at))
}

/// Puts the thread's saved locals, pointer arrays, step count, the launch limits and a named barrier it was waiting on into the
/// machine.
fn load_state(m: &mut Machine<'_>, b: &BlockRun<'_>, t: &mut ThreadRun<'_>) {
    m.locals = std::mem::take(&mut t.locals);
    m.ptr_arrays = std::mem::take(&mut t.ptr_arrays);
    m.steps = t.steps;
    m.weak_failed = std::mem::take(&mut t.weak_failed);
    m.limit = b.limit;
    m.yields = b.yields;
    if let Some((id, phase)) = t.named_acq.take() {
        m.named_acquire(id, phase);
    }
}

/// Takes the thread's per-thread state back out of the finished phase's context.
fn save_ctx(t: &mut ThreadRun<'_>, c: ThreadCtx<'_>) {
    t.private = c.private;
    t.asyncq = c.asyncq;
    t.unfenced_global = c.unfenced_global;
    t.wg_reads_open = c.wg_reads_open;
    t.wg_reads = c.wg_reads;
    t.wg_fence = c.wg_fence;
    t.tc_reads = c.tc_reads;
}

/// What a phase runs against: the block's shared memory and peers, the global log, the scratch allocations and the edges.
struct PhaseMem<'x> {
    mem: &'x mut BlockMem,
    peers: Peers<'x>,
    global: &'x mut Log,
    scratch: &'x mut [Option<AllocMem>],
    edges: &'x mut Edges,
}

/// The phase context of thread `t` of block `b`: its place in the launch, its per-thread state moved out of `t`, and the shared
/// memory, global log, scratch allocations and edges it runs against.
fn thread_ctx<'y>(
    b: &BlockRun<'_>,
    t: &mut ThreadRun<'_>,
    against: &'y mut PhaseMem<'_>,
) -> ThreadCtx<'y> {
    let mem = &mut *against.mem;
    let peers = Peers {
        before: &mut *against.peers.before,
        after: &mut *against.peers.after,
    };
    let (global, scratch, edges) = (
        &mut *against.global,
        &mut *against.scratch,
        &mut *against.edges,
    );
    ThreadCtx {
        launch: b.launch,
        block_idx: b.idx,
        thread_idx: t.idx,
        block_lin: b.lin,
        thread_lin: t.lin,
        subgroup: b.sg,
        device: b.place.device,
        cluster: b.place.cluster,
        block_base: b.place.block_base,
        stride: b.place.stride,
        private: std::mem::take(&mut t.private),
        asyncq: std::mem::take(&mut t.asyncq),
        unfenced_global: std::mem::take(&mut t.unfenced_global),
        wg_reads_open: std::mem::take(&mut t.wg_reads_open),
        wg_reads: std::mem::take(&mut t.wg_reads),
        wg_fence: std::mem::take(&mut t.wg_fence),
        tc_reads: std::mem::take(&mut t.tc_reads),
        block: mem,
        peers,
        tmem_loads: Vec::new(),
        tmem_stores: Vec::new(),
        peer: None,
        global,
        scratch,
        sync: edges,
        site: (MemoryOrder::Relaxed, Scope::Device),
        deferred: None,
    }
}

/// Run one thread until it finishes or reaches a barrier.
fn run_phase<'a>(
    b: &BlockRun<'a>,
    t: &mut ThreadRun<'a>,
    mut against: PhaseMem<'_>,
    args: &mut [KernelArg],
) -> Result<(), KernelTrap> {
    let ctx = thread_ctx(b, t, &mut against);
    let mut m = Machine::new(b.k, args, Some(ctx));
    let module = b.module.map(|(m, _)| m);
    if let Some((module, _)) = b.module {
        // the thread may be inside a callee: put its function, locals' types and buffer map back
        m = m.with_module(module, t.fn_idx);
        m.k = &module.fns[t.fn_idx as usize];
        m.local_tys = m.k.locals.iter().map(|d| d.ty()).collect();
        m.bufmap = std::mem::take(&mut t.bufmap);
    }
    load_state(&mut m, b, t);
    let pending = std::mem::take(&mut t.pending);
    let stop = if t.started {
        m.perform_pending(pending)
            .and_then(|()| m.resume(&mut t.stack, module))
    } else {
        t.started = true;
        t.stack = initial_stack(b.k);
        m.bind_args().and_then(|()| m.resume(&mut t.stack, module))
    };
    t.locals = std::mem::take(&mut m.locals);
    t.ptr_arrays = std::mem::take(&mut m.ptr_arrays);
    t.steps = m.steps;
    t.weak_failed = std::mem::take(&mut m.weak_failed);
    t.fn_idx = m.fn_idx;
    t.bufmap = std::mem::take(&mut m.bufmap);
    let launched = std::mem::take(&mut m.launched);
    if let Some(c) = m.ctx.take() {
        save_ctx(t, c);
    }
    against.edges.launched.extend(launched);
    if against.edges.launched.len() > MAX_LAUNCHES {
        return Err(KernelTrap::Unsupported("more than 2048 launched grids"));
    }
    t.status = status_after(stop?, t);
    if matches!(t.status, Status::Done) && !t.asyncq.is_empty() {
        return Err(KernelTrap::AsyncUnwaited);
    }
    Ok(())
}

/// Where a thread is once it stopped: done, or waiting at a barrier or a collective (holding its contribution).
fn status_after(stop: Stop, t: &mut ThreadRun<'_>) -> Status {
    match stop {
        Stop::Done => Status::Done,
        Stop::Yield => Status::Yielded,
        Stop::Barrier { scope, at } => Status::Waiting { scope, at },
        Stop::NamedWait { id, phase } => Status::NamedWait { id, phase },
        Stop::Collective { scope, at, c } => {
            t.contrib = Some(c);
            Status::Waiting { scope, at }
        }
        Stop::Fact { at, c } => {
            t.fact = Some(c);
            Status::Waiting {
                scope: Scope::Subgroup,
                at,
            }
        }
        Stop::Tuple { scope, at, c } => {
            t.tuple = Some(c);
            Status::Waiting { scope, at }
        }
        Stop::Wgmma { at, c } => {
            t.wgmma = Some(c);
            Status::Waiting {
                scope: Scope::Warpgroup,
                at,
            }
        }
        Stop::WgmmaCommit => {
            let open = std::mem::take(&mut t.wg_open);
            t.wg_groups.push_back(open);
            Status::Runnable
        }
        Stop::WgmmaWait { pending } => {
            land_wgmma(t, pending);
            Status::Runnable
        }
        Stop::Mma { at, c } => {
            t.mma = Some(c);
            Status::Waiting {
                scope: Scope::Subgroup,
                at,
            }
        }
        Stop::MbarWait {
            alloc,
            index,
            parity,
        } => Status::MbarWait {
            alloc,
            index,
            parity,
        },
        Stop::MatrixStore { at, c } => {
            t.matrix_store = Some(c);
            Status::Waiting {
                scope: Scope::Subgroup,
                at,
            }
        }
        Stop::Matrix { at, c } => {
            t.matrix = Some(c);
            Status::Waiting {
                scope: Scope::Subgroup,
                at,
            }
        }
    }
}

/// A collective whose every lane has arrived: compute the results and put each in its lane's local. It exchanges
/// registers and orders no memory, so no epoch is counted.
fn deliver(
    members: &mut [ThreadRun<'_>],
    module: Option<(&Module, u32)>,
) -> Result<(), KernelTrap> {
    let lanes: Vec<Contribution> = members
        .iter()
        .map(|t| t.contrib.expect("every lane contributed"))
        .collect();
    let out = results(&lanes, &mut |f, a, b| match module {
        Some((m, _)) => super::kernel_call::eval_combine(m, f, a, b),
        None => Err(KernelTrap::Unsupported(
            "a combining collective outside a module (check_kernel refuses it)",
        )),
    })?;
    for ((t, c), v) in members.iter_mut().zip(&lanes).zip(out) {
        t.locals[c.result as usize] = Some(v);
        t.contrib = None;
    }
    Ok(())
}

/// A `Stmt::LaneFact` whose every lane has arrived: in each aligned run of `group` lanes, neighbouring values must hold the
/// relation, or the fact is false. A lane that has returned never arrives (the rendezvous then fails as a mismatch), so
/// no run is checked with a missing lane.
fn check_lane_fact(members: &mut [ThreadRun<'_>]) -> Result<(), KernelTrap> {
    let lanes: Vec<LaneFactContribution> = members
        .iter_mut()
        .map(|t| t.fact.take().expect("every lane contributed"))
        .collect();
    let Some(first) = lanes.first() else {
        return Ok(());
    };
    let group = first.group.max(1) as usize;
    for run in lanes.chunks(group) {
        for w in run.windows(2) {
            let step = match w[0].relation {
                LaneRelation::Contiguous => 1,
                LaneRelation::Constant => 0,
            };
            if w[1].value != w[0].value + step {
                return Err(KernelTrap::AssumptionViolated);
            }
        }
    }
    Ok(())
}

/// A tuple collective whose every lane has arrived: fold the lanes' states under the combine function and put each
/// lane's state in its result locals.
fn deliver_tuple(
    members: &mut [ThreadRun<'_>],
    module: Option<(&Module, u32)>,
) -> Result<(), KernelTrap> {
    let lanes: Vec<TupleContribution> = members
        .iter_mut()
        .map(|t| *t.tuple.take().expect("every lane contributed"))
        .collect();
    let out = tuple_results(&lanes, &mut |f, a, b| match module {
        Some((m, _)) => super::kernel_call::eval_combine_tuple(m, f, a, b),
        None => Err(KernelTrap::Unsupported(
            "a combining collective outside a module (check_kernel refuses it)",
        )),
    })?;
    for ((t, c), state) in members.iter_mut().zip(&lanes).zip(out) {
        for (local, v) in c.results.iter().zip(state) {
            t.locals[*local as usize] = Some(v);
        }
    }
    Ok(())
}

/// A wgmma whose 128 threads have all arrived: compute `D` and queue each thread's fragment on it, to land at the wait
/// that covers its group. Like an MMA it orders no memory.
fn deliver_wgmma(members: &mut [ThreadRun<'_>]) -> Result<(), KernelTrap> {
    let lanes = members
        .iter_mut()
        .map(|t| {
            let mut c = *t.wgmma.take().expect("every thread handed over");
            if c.scale_d {
                c.c = wgmma_accumulator(t, c.d)?;
            }
            Ok(c)
        })
        .collect::<Result<Vec<WgmmaContribution>, KernelTrap>>()?;
    let out = wgmma_compute(&lanes)?;
    for ((t, c), frag) in members.iter_mut().zip(&lanes).zip(out) {
        t.wg_open.push((c.d, frag));
    }
    Ok(())
}

/// What a `Wgmma` with `scale_d` adds to: `d` as it will be once this thread's in-flight results for it have landed. PTX
/// ISA 9.5 9.7.17.7.1 orders the accumulator accesses of several `wgmma`s of one shape with no fence between them, so a
/// chain issued before one wait adds up.
fn wgmma_accumulator(t: &ThreadRun<'_>, d: u32) -> Result<Vec<Val>, KernelTrap> {
    let mem = t
        .private
        .get(d as usize)
        .and_then(Option::as_ref)
        .ok_or(KernelTrap::Unsupported("a fragment that is not Private"))?;
    // oldest first, so a later result is found before an earlier one from the back
    let pending: Vec<&[Val]> = t
        .wg_groups
        .iter()
        .chain(std::iter::once(&t.wg_open))
        .flatten()
        .filter(|(at, _)| *at == d)
        .map(|(_, frag)| frag.as_slice())
        .collect();
    (0..mem.init.len())
        .map(
            |i| match pending.iter().rev().find_map(|frag| frag.get(i)) {
                Some(v) => Ok(*v),
                None if mem.init[i] => Ok(load_val(&mem.bytes, i, mem.dtype)),
                None => Err(KernelTrap::UninitializedPrivate { alloc: d }),
            },
        )
        .collect()
}

/// Land this thread's committed wgmma groups until at most `pending` remain in flight.
fn land_wgmma(t: &mut ThreadRun<'_>, pending: u32) {
    while t.wg_groups.len() > pending as usize {
        for (d, frag) in t.wg_groups.pop_front().expect("longer than pending") {
            if let Some(mem) = t.private[d as usize].as_mut() {
                for (i, v) in frag.into_iter().enumerate() {
                    mem.set(i, v);
                }
            }
        }
    }
}

/// An MMA whose every lane has arrived: compute `D` and store each lane's fragment in its `Private` array. Like a
/// collective it exchanges registers and orders no memory.
fn deliver_mma(members: &mut [ThreadRun<'_>]) -> Result<(), KernelTrap> {
    let lanes: Vec<MmaContribution> = members
        .iter_mut()
        .map(|t| *t.mma.take().expect("every lane handed over"))
        .collect();
    let out = compute(&lanes)?;
    for ((t, c), frag) in members.iter_mut().zip(&lanes).zip(out) {
        let mem = t.private[c.d as usize]
            .as_mut()
            .ok_or(KernelTrap::Unsupported(
                "an MMA fragment that is not Private",
            ))?;
        for (i, v) in frag.into_iter().enumerate() {
            mem.set(i, v);
        }
    }
    Ok(())
}

/// A matrix load whose every lane has arrived: distribute the tiles and store each lane's fragment in its `Private`
/// array. The rows were read (and race-checked) when the lanes arrived, so this orders no memory.
fn deliver_matrix(members: &mut [ThreadRun<'_>]) -> Result<(), KernelTrap> {
    let lanes: Vec<MatrixContribution> = members
        .iter_mut()
        .map(|t| *t.matrix.take().expect("every lane handed over"))
        .collect();
    let out = distribute(&lanes)?;
    for ((t, c), frag) in members.iter_mut().zip(&lanes).zip(out) {
        let mem = t.private[c.dst as usize]
            .as_mut()
            .ok_or(KernelTrap::Unsupported(
                "a matrix fragment that is not Private",
            ))?;
        for (i, v) in frag.into_iter().enumerate() {
            mem.set(i, v);
        }
    }
    Ok(())
}

/// A matrix store whose every lane has arrived: assemble the tiles and leave each supplying lane the writes of its line,
/// which it performs (and logs) when it next runs, so a race with another lane's access is the usual `DataRace`.
fn deliver_matrix_store(members: &mut [ThreadRun<'_>]) -> Result<(), KernelTrap> {
    let lanes: Vec<StoreContribution> = members
        .iter_mut()
        .map(|t| *t.matrix_store.take().expect("every lane handed over"))
        .collect();
    let rows = assemble(&lanes)?;
    for ((t, c), row) in members.iter_mut().zip(&lanes).zip(rows) {
        let (Some((alloc, first, ty)), Some(vals)) = (c.row, row) else {
            continue;
        };
        for (j, value) in vals.into_iter().enumerate() {
            t.pending.push(PendingStore {
                alloc,
                index: ScalarExpr::ConstInt(first + j as i128, ty),
                value,
            });
        }
    }
    Ok(())
}

/// The threads a barrier of `scope` reached by thread `lin` synchronizes.
fn group_of(b: &BlockRun<'_>, scope: Scope, lin: u32, total: u32) -> Range<u32> {
    match scope {
        Scope::Subgroup => {
            let s = lin / b.sg;
            (s * b.sg)..((s + 1) * b.sg).min(total)
        }
        Scope::Warpgroup => {
            let w = 4 * b.sg;
            let s = lin / w;
            (s * w)..((s + 1) * w).min(total)
        }
        _ => 0..total,
    }
}

/// The groups whose threads are all waiting at one barrier, each once. Traps when a waiting group has a finished member.
fn ready_groups(
    b: &BlockRun<'_>,
    threads: &[ThreadRun<'_>],
) -> Result<Vec<(Scope, Range<u32>)>, KernelTrap> {
    let total = threads.len() as u32;
    let mut groups: Vec<(Scope, Range<u32>)> = Vec::new();
    for t in threads.iter() {
        let Status::Waiting { scope, at } = t.status else {
            continue;
        };
        let group = group_of(b, scope, t.lin, total);
        let members = &threads[group.start as usize..group.end as usize];
        if members.iter().any(|m| m.status == Status::Done) {
            return Err(KernelTrap::BarrierMismatch);
        }
        let all_here = members
            .iter()
            .all(|m| m.status == (Status::Waiting { scope, at }));
        if all_here
            && !groups
                .iter()
                .any(|(_, g)| g.start == group.start && g.end == group.end)
        {
            groups.push((scope, group));
        }
    }
    Ok(groups)
}

/// Release every group whose threads are all waiting at one barrier, and count the release so
/// the accesses before it are ordered against the ones after. Traps when a group can never be
/// released (a member finished) or when nothing at all can be.
fn release(
    b: &BlockRun<'_>,
    threads: &mut [ThreadRun<'_>],
    mem: &mut BlockMem,
) -> Result<(), KernelTrap> {
    let groups = ready_groups(b, threads)?;
    if groups.is_empty() {
        return Err(KernelTrap::BarrierMismatch);
    }
    for (scope, group) in groups {
        let members = &mut threads[group.start as usize..group.end as usize];
        if members.iter().all(|t| t.wgmma.is_some()) {
            deliver_wgmma(members)?;
        } else if members.iter().all(|t| t.mma.is_some()) {
            deliver_mma(members)?;
        } else if members.iter().all(|t| t.matrix.is_some()) {
            deliver_matrix(members)?;
        } else if members.iter().all(|t| t.matrix_store.is_some()) {
            deliver_matrix_store(members)?;
        } else if members.iter().all(|t| t.fact.is_some()) {
            check_lane_fact(members)?;
        } else if members.iter().all(|t| t.tuple.is_some()) {
            deliver_tuple(members, b.module)?;
        } else if members.iter().all(|t| t.contrib.is_some()) {
            deliver(members, b.module)?;
        } else if scope == Scope::Subgroup {
            mem.sub_epoch[(group.start / b.sg) as usize] += 1;
        } else {
            mem.block_epoch += 1;
        }
        for t in members {
            t.status = Status::Runnable;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! `release` on hand-built thread states. A checked kernel cannot reach most of these (the
    //! checker rejects the divergent control that would strand a barrier), so the guards are
    //! pinned here directly instead of being left as code no test can fire.

    use super::*;
    use crate::kernel::Block as Body;
    use unpopped_vocab::ElementKind;

    const BLOCK: Scope = Scope::Block;
    const SUB: Scope = Scope::Subgroup;

    fn wait(scope: Scope, at: usize) -> Status {
        Status::Waiting { scope, at }
    }

    /// Release `statuses` (one thread each, subgroup size `sg`); the new statuses and epochs.
    fn released(
        statuses: &[Status],
        sg: u32,
    ) -> (Result<(), KernelTrap>, Vec<Status>, u32, Vec<u32>) {
        let n = statuses.len() as u32;
        let k = KernelFn::new("t", ElementKind::F32, vec![], vec![], Body::default());
        let b = BlockRun {
            k: &k,
            module: None,
            launch: LaunchShape::new([n, 1, 1], [1, 1, 1]),
            lens: &[],
            sg,
            idx: [0; 3],
            lin: 0,
            limit: STEP_LIMIT,
            lenient: Leniency::default(),
            yields: false,
            place: DevicePlace {
                device: 0,
                block_base: 0,
                cluster: 0,
                stride: 0,
            },
        };
        let mut threads: Vec<ThreadRun<'_>> = statuses
            .iter()
            .enumerate()
            .map(|(i, s)| ThreadRun {
                idx: [i as u32, 0, 0],
                lin: i as u32,
                stack: Vec::new(),
                locals: Vec::new(),
                ptr_arrays: Vec::new(),
                private: Vec::new(),
                asyncq: AsyncQueue::default(),
                unfenced_global: Vec::new(),
                wg_reads_open: Vec::new(),
                wg_reads: std::collections::VecDeque::new(),
                wg_fence: Default::default(),
                tc_reads: Vec::new(),
                steps: 0,
                weak_failed: Vec::new(),
                started: true,
                status: *s,
                fn_idx: 0,
                bufmap: Vec::new(),
                contrib: None,
                mma: None,
                matrix: None,
                matrix_store: None,
                pending: Vec::new(),
                tuple: None,
                fact: None,
                wgmma: None,
                wg_open: Vec::new(),
                wg_groups: std::collections::VecDeque::new(),
                named_acq: None,
            })
            .collect();
        let mut mem = BlockMem {
            shared: Vec::new(),
            log: Log::new(),
            ptr_shared: Default::default(),
            block_epoch: 0,
            sub_epoch: vec![0; n.div_ceil(sg) as usize],
            mbar: Default::default(),
            bulk_reads: Default::default(),
            named: Default::default(),
            same_value_writes: false,
            per_op_rounding: false,
            tmem: Default::default(),
        };
        let r = release(&b, &mut threads, &mut mem);
        let now = threads.iter().map(|t| t.status).collect();
        (r, now, mem.block_epoch, mem.sub_epoch)
    }

    #[test]
    fn a_block_barrier_releases_when_every_thread_waits_at_it() {
        let (r, now, block, sub) = released(&[wait(BLOCK, 1); 4], 2);
        assert_eq!(r, Ok(()));
        assert_eq!(now, vec![Status::Runnable; 4]);
        assert_eq!((block, sub), (1, vec![0, 0]));
    }

    #[test]
    fn a_subgroup_barrier_releases_only_its_subgroup() {
        let s = [
            wait(SUB, 1),
            wait(SUB, 1),
            Status::Runnable,
            Status::Runnable,
        ];
        let (r, now, block, sub) = released(&s, 2);
        assert_eq!(r, Ok(()));
        assert_eq!(
            now,
            vec![Status::Runnable; 4],
            "threads 2 and 3 were never waiting"
        );
        assert_eq!((block, sub), (0, vec![1, 0]));
        let s = [wait(SUB, 1), wait(SUB, 1), wait(SUB, 2), Status::Runnable];
        let (_, now, ..) = released(&s, 2);
        assert_eq!(now[2], wait(SUB, 2), "its subgroup is not complete");
    }

    #[test]
    fn threads_waiting_at_different_barriers_are_never_released() {
        let (r, ..) = released(&[wait(BLOCK, 1), wait(BLOCK, 2)], 2);
        assert_eq!(r, Err(KernelTrap::BarrierMismatch));
        // The same statement at a different scope is a different barrier too.
        let (r, ..) = released(&[wait(BLOCK, 1), wait(SUB, 1)], 2);
        assert_eq!(r, Err(KernelTrap::BarrierMismatch));
    }

    #[test]
    fn a_finished_member_strands_its_group_even_when_another_group_could_go() {
        // Subgroup 0 has a finished lane; subgroup 1 is complete. Releasing subgroup 1 and
        // reporting later would hide which group was stranded.
        let s = [wait(SUB, 1), Status::Done, wait(SUB, 2), wait(SUB, 2)];
        let (r, ..) = released(&s, 2);
        assert_eq!(r, Err(KernelTrap::BarrierMismatch));
    }
    fn at(scope: Scope, at: usize) -> Option<BlockStop> {
        Some(BlockStop::Wait { scope, at })
    }

    fn dev(n: usize) -> Option<BlockStop> {
        at(Scope::Device, n)
    }

    fn clu(n: usize) -> Option<BlockStop> {
        at(Scope::Cluster, n)
    }

    #[test]
    fn the_grid_is_released_only_when_every_block_waits_at_one_device_barrier() {
        let done = Some(BlockStop::Done);
        let one = [0, 0, 0];
        assert_eq!(grid_release(&[done, done], &[0, 0]), Ok(Released::Finished));
        assert_eq!(
            grid_release(&[dev(3), dev(3), dev(3)], &one),
            Ok(Released::Grid)
        );
        // a finished block strands the others, wherever it sits in the order
        for stops in [[done, dev(3)], [dev(3), done]] {
            assert_eq!(
                grid_release(&stops, &[0, 0]),
                Err(KernelTrap::BarrierMismatch)
            );
        }
        // blocks waiting at different barriers can never be released
        assert_eq!(
            grid_release(&[dev(3), dev(4)], &[0, 0]),
            Err(KernelTrap::BarrierMismatch)
        );
        // a Device wait beside a Cluster wait cannot be released either
        assert_eq!(
            grid_release(&[dev(3), clu(3)], &[0, 1]),
            Err(KernelTrap::BarrierMismatch)
        );
    }

    #[test]
    fn a_cluster_is_released_on_its_own_and_a_finished_cluster_strands_nobody() {
        let done = Some(BlockStop::Done);
        // clusters 0 = blocks 0,1 and 1 = blocks 2,3
        let c = [0, 0, 1, 1];
        assert_eq!(
            grid_release(&[clu(1), clu(1), clu(2), clu(2)], &c),
            Ok(Released::Clusters(vec![0, 1]))
        );
        // cluster 1 finished: cluster 0 still goes on
        assert_eq!(
            grid_release(&[clu(1), clu(1), done, done], &c),
            Ok(Released::Clusters(vec![0]))
        );
        // a block finished inside a waiting cluster strands it, and so do different barriers
        assert_eq!(
            grid_release(&[clu(1), done, done, done], &c),
            Err(KernelTrap::BarrierMismatch)
        );
        assert_eq!(
            grid_release(&[clu(1), clu(2), done, done], &c),
            Err(KernelTrap::BarrierMismatch)
        );
    }
}
