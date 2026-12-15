// SPDX-License-Identifier: MIT OR Apache-2.0
//! Why a kernel run stopped without finishing: the one type the evaluators, the memory rules and the call machinery all
//! report in. A leaf module, so none of them has to reach back into `kernel_eval` for it (ROADMAP U35); the path
//! `kernel_eval::KernelTrap` is kept by a re-export.

use crate::kernel::KernelError;

/// Why a run stopped without finishing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelTrap {
    /// `check_kernel` refuses the kernel; the interpreter never runs a malformed one.
    Malformed(KernelError),
    /// The arguments do not match the parameters.
    ArgMismatch(&'static str),
    /// A launch bound the storage of a `restrict` parameter ([`KernelFn::restrict_params`]) a second time: a pointer array
    /// names it. Raised before any thread runs.
    ///
    /// [`KernelFn::restrict_params`]: crate::kernel::KernelFn::restrict_params
    RestrictAliased {
        /// The `restrict` parameter.
        param: u32,
    },
    /// A `For` with `step == 0`.
    ZeroStep,
    /// A call would give a function more activations than its `max_depth` (ROADMAP U49).
    DepthExceeded {
        /// The index of the function in the module.
        function: u32,
        /// Its declared bound.
        limit: u32,
    },
    /// More than `STEP_LIMIT` (`kernel_eval`) statements.
    StepLimit,
    /// A coordinate outside its buffer's logical shape.
    OutOfBounds {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// A `Place::Raw` whose byte offset is negative or not a multiple of the access type's size (ROADMAP U9c).
    MisalignedAccess {
        /// The buffer parameter index.
        buffer: u32,
        /// The byte offset the kernel computed.
        byte_offset: i128,
    },
    /// A bindless handle that names no entry of its table.
    BindlessHandle {
        /// The handle the kernel computed.
        handle: u32,
        /// The table's length.
        entries: u32,
    },
    /// A construct this interpreter does not evaluate (named), by design not guessed at.
    Unsupported(&'static str),
    /// A `Place::Peer` names a device rank outside the launch.
    DeviceRankOutOfRange {
        /// The rank the kernel computed.
        rank: i128,
    },
    /// A `Place::ClusterPeer` names a block rank outside the cluster.
    ClusterRankOutOfRange {
        /// The rank the kernel computed.
        rank: i128,
    },
    /// An index outside a launched kernel's allocation (never wrapped, never silent).
    AllocOutOfBounds {
        /// The allocation index.
        alloc: u32,
    },
    /// A launch's `dyn_layout` does not bind to a layout the checker accepts (`docs/design-dynamic-layout.md` section 3): a parameter
    /// without an integer argument, a bound leaf that is not a valid shape or stride, a size that is not the extent, a layout
    /// that is not injective or that exceeds the extent, or one too large to prove injective. Raised before the first statement.
    DynLayout {
        /// The allocation index.
        alloc: u32,
        /// The rule, in words.
        why: &'static str,
    },
    /// A block ran past the step limit after an acquire-class atomic while later blocks had not yet run. The
    /// oracle runs blocks in order, so a wait on a later block's write can never be satisfied: this is that wait, named,
    /// not a hang (`docs/question-u4-memory-model.md`, sub-question 1; the `Device` barrier model of S6 would run it).
    CrossBlockWait,
    /// Under [`run_launch_scheduled`](super::kernel_launch::run_launch_scheduled): the running blocks kept switching and
    /// nothing a thread can read changed, so no interleaving of them finishes (a wait with no producer).
    NoProgress {
        /// The launch-wide indices of the blocks still running.
        blocks: Vec<u32>,
    },
    /// A read of a `Shared` element no thread has stored. Shared memory is not zero-filled: a
    /// zero would hide the missing-barrier bug the memory space exists to catch.
    UninitializedShared {
        /// The allocation index.
        alloc: u32,
    },
    /// A read of a `Global` scratch element no thread of the launch has stored.
    UninitializedScratch {
        /// The allocation index.
        alloc: u32,
    },
    /// A read of a `Private` element this thread has not stored.
    UninitializedPrivate {
        /// The allocation index.
        alloc: u32,
    },
    /// Threads of one barrier's scope did not all reach the same barrier: one finished while
    /// peers waited, or they waited at different barriers and none could be released.
    BarrierMismatch,
    /// Two threads touched one element with no ordering between them and at least one wrote it:
    /// a store racing a store, or a read of another thread's store.
    DataRace,
    /// A thread touched a `Shared` element that one of its own `CopyAsync` copies has not yet landed on (read it,
    /// stored it, or copied onto it again before the `AsyncWait` that covers the copy). Hardware gives the old or
    /// the new value; a reference should not.
    AsyncRace {
        /// The allocation index.
        alloc: u32,
    },
    /// Tensor memory used outside its contract (PTX ISA 9.5 9.7.18.1.2, 9.7.18.7.1): a `tcgen05` statement on a `Tensor`
    /// allocation that is not allocated, an allocation twice, a deallocation that does not match, an allocation after
    /// `tcgen05.relinquish_alloc_permit`, a column count that grows between two allocations, or an allocation never
    /// deallocated before the block ended.
    TmemMisuse {
        /// What went wrong.
        what: &'static str,
    },
    /// A thread finished with `CopyAsync` or `CopyBulkStore` copies it never waited for (committed or not).
    AsyncUnwaited,
    /// A global element was accessed while a [`Stmt::CopyBulkStore`](crate::kernel::Stmt::CopyBulkStore) was still
    /// writing it: no [`Stmt::BulkWait`](crate::kernel::Stmt::BulkWait) of the issuing thread had covered the copy.
    BulkStoreRace {
        /// The buffer index.
        buffer: u32,
    },
    /// An async-proxy read ([`Stmt::Wgmma`](crate::kernel::Stmt::Wgmma) or `Tcgen05Mma` tiles) reached a `Shared`
    /// element whose last write was a generic-proxy store not followed by that writer's own
    /// [`Stmt::ProxyFence`](crate::kernel::Stmt::ProxyFence) (PTX ISA 9.5, 9.7.17.7.1: "An async proxy fence must be
    /// used ..."). Hardware may read the old or the new value.
    MissingProxyFence {
        /// The allocation index.
        alloc: u32,
    },
    /// A [`Stmt::Wgmma`](crate::kernel::Stmt::Wgmma) used a register fragment that no
    /// [`Stmt::WgmmaFence`](crate::kernel::Stmt::WgmmaFence) ordered after its earlier accesses (PTX ISA 9.5, 9.7.17.7.1:
    /// "Otherwise, the behavior is undefined").
    MissingWgmmaFence {
        /// The fragment's allocation index.
        alloc: u32,
    },
    /// An async-proxy read of a **global** buffer element (the source of a [`Stmt::CopyBulk`](crate::kernel::Stmt::CopyBulk) or
    /// `CopyUnpack`, a `cp.async.bulk`) whose last write was a generic-proxy store that no [`Stmt::ProxyFence`](crate::kernel::Stmt::ProxyFence) over `Global` of the
    /// writer's own has followed (ROADMAP U51; PTX ISA 9.5, 9.7.10.28.2: "Accessing the same memory location across multiple proxies
    /// needs a cross-proxy fence", 9.7.15.4: `fence.proxy.async.global`; 8.7: operations are morally strong only if "performed via the
    /// same proxy", so the pair is a data race without the fence). Hardware may read the old or the new value.
    MissingProxyFenceGlobal {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// A generic-proxy `Store` to a `Shared` element that a `wgmma` of this block is still reading (the operation has been issued and
    /// no thread's `WgmmaWait` has yet retired the group that read it), or that a `Tcgen05Mma` is still reading (its issuing thread has
    /// not yet executed a `Tcgen05Commit`) (ROADMAP U51, the opposite hazard). PTX ISA 9.5, 9.7.17.4: "The
    /// completion of a wgmma.mma_async operation is followed by an implicit generic-async proxy fence", so a generic write ordered
    /// after the completion is safe and one before it is not (8.7.1: conflicting operations that are not morally strong and not
    /// related in causality order are a data race; the generic and async proxies are not morally strong to each other, 8.7). The
    /// oracle models the schedule-dependent half: a store that runs while the read is in flight. Hardware may read the old or the
    /// new value.
    WriteToInFlightAsyncRead {
        /// The allocation index.
        alloc: u32,
    },
    /// An access of a tensor-memory cell a `Stmt::Tcgen05St` wrote while its thread has not yet executed a
    /// `Stmt::Tcgen05WaitSt` (PTX ISA 9.5 9.7.18.8.5: the store is asynchronous and the wait blocks until it has
    /// completed). A write of a cell an unwaited `tcgen05.ld` read is [`KernelTrap::WriteToInFlightAsyncRead`].
    TensorStoreUnwaited {
        /// The allocation index.
        alloc: u32,
    },
    /// A generic-proxy `Store` to a **global** buffer element that a [`Stmt::CopyBulk`](crate::kernel::Stmt::CopyBulk) or
    /// `CopyUnpack` is still reading: the copy is issued and no thread of the issuing block has yet completed an
    /// [`Stmt::MbarWait`](crate::kernel::Stmt::MbarWait) on its barrier for the phase that counts its bytes (ROADMAP U51;
    /// PTX ISA 9.5, 9.7.10.28.2: the copy is performed in the async proxy; 8.7.1: a conflict not ordered is a data race).
    /// Hardware may copy the old or the new value.
    WriteToInFlightAsyncReadGlobal {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// A vector access (a `Load` into, or a `Store` of, a packed local: ROADMAP U15) whose first element is not a multiple of the
    /// lane count: one 128-bit access is aligned to its own width, as `uint4` and `float4` accesses are.
    UnalignedVectorAccess {
        /// The lanes of the access.
        lanes: u8,
    },
    /// An `mbarrier` used outside its contract: arriving at or waiting on one never initialised, initialised with an
    /// arrival count below 1, more arrivals than are pending, or a parity other than 0 or 1.
    MbarrierMisuse {
        /// What was wrong.
        what: &'static str,
    },
    /// Every thread that has not finished waits on an `mbarrier` phase (or at a barrier) that no running thread can
    /// complete.
    MbarrierDeadlock,
    /// A `Stmt::Assume` whose condition was false in a thread that reached it (ROADMAP U50: undefined behaviour on a device, a
    /// typed trap in the oracle).
    AssumptionViolated,
    /// A thread executed `Stmt::Trap` (ROADMAP U48(c)).
    DeviceTrap,
}
