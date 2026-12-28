// SPDX-License-Identifier: MIT OR Apache-2.0
//! **One checker-valid kernel (or module) per [`Stmt`] variant** (ROADMAP U60, asked by vulkane), for an emitter's
//! decline test: the checker passes the fixture, so the refusal an emitter's test sees is the EMITTER's own text.
//!
//! Behind the `fixtures` cargo feature (and in this crate's own tests); a normal build does not carry it.
//!
//! * [`fixtures`] lists `(variant name, Fixture)` in the order of the `Stmt` enum; [`fixture`] looks one up.
//! * [`needs`] says in a few words what a fixture needs that is unusual (a module, a launch, tensor memory, ...).
//! * [`variant_name`] is an **exhaustive `match` with no wildcard arm**: a new `Stmt` variant is a compile error
//!   under the feature until it is listed in the `variants!` call below, and [`ALL`] is generated from that same list.
//!   The unit tests then assert that every name in [`ALL`] has exactly one fixture, that every fixture passes
//!   [`crate::kernel::check_kernel`] / [`crate::kernel::check_module`], and that each fixture really contains a statement of its own variant.
//!
//! **The second form** (ROADMAP U62): [`fixtures_simplest`] gives every kernel fixture the smallest launch `check_kernel` admits (an
//! emitter that stops at a launch shape or an allocation before it reaches the statement arm reaches it here), [`fixtures_integer`]
//! the fixtures that have an integer-typed form (an emitter that declines every `F32` kernel on its dtype), [`fixtures_u64_compute`]
//! the `mbarrier` and copy fixtures with a `U64` compute type, and [`launch_needs`] names, per fixture, the launch and
//! allocation features it needs. **The four `Module` fixtures (`CollectiveTuple`, `Call`, `CallTuple`, `ExternCall`) have no
//! `lower_kernel` entry**: they are checked with `check_module` and an emitter lowers them through its module entry.
//!
//! The fixtures are small and are not meant to compute anything useful (the oracle may trap on some, for example a
//! fragment read before it is written): they are meant to be *valid* and to contain the one statement.

use crate::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use crate::ir::{BinaryOp, ReduceOp, ScalarExpr};
use crate::kernel::{
    AccessMark, AggregateMember, AtomicOp, Block, BodyText, BufferRole, CacheHint, CallArg,
    CollectiveKind, Effects, ExternDecl, GridRegisterOp, GroupKind, HardwareCounter,
    ImageQueryKind, KernelError, KernelFn, L1Eviction, L2Eviction, L2Hint, LaneRelation,
    LaunchStream, LocalDecl, LocalGroup, Major, MbarClusterOp, MbarClusterTarget, MemoryOrder,
    Module, OperandLayout, Param, ParamKind, Place, PrintPart, PtrBase, PtrCompareOp, PtrExpr,
    ReleaseAsyncKind, SampleAddress, SampleFilter, Stmt, SurfaceBoundary, Swizzle, TargetBody,
    Tcgen05CpShape, TensorMapField, TileShapeOp, TmemShape, Unroll, check_kernel,
};
use crate::mma::MmaAtom;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const F16: ElementKind = ElementKind::F16;
const BF16: ElementKind = ElementKind::Bf16;
const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;
const U64: ElementKind = ElementKind::U64;
const U8: ElementKind = ElementKind::U8;

/// A fixture: a kernel `check_kernel` accepts, or a module `check_module` accepts at `entry`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[allow(
    clippy::large_enum_variant,
    reason = "a fixture is a test value: boxing `Kernel` would change what a consumer's `Fixture::Kernel(k)` pattern binds"
)]
pub enum Fixture {
    /// A single kernel, checked with `check_kernel`.
    Kernel(KernelFn),
    /// A module, checked with `check_module(&module, entry)`.
    Module {
        /// The functions and declarations.
        module: Module,
        /// The entry function's index in `module.fns`.
        entry: u32,
    },
}

impl Fixture {
    /// Run the checker that suits this fixture.
    ///
    /// # Errors
    /// The checker's error, if the fixture is not valid (a fixture of this module always is).
    pub fn check(&self) -> Result<(), crate::kernel::KernelError> {
        match self {
            Self::Kernel(k) => crate::kernel::check_kernel(k),
            Self::Module { module, entry } => crate::kernel::check_module(module, *entry),
        }
    }

    /// Every function of the fixture: the one kernel, or every function of the module.
    #[must_use]
    pub fn functions(&self) -> Vec<&KernelFn> {
        match self {
            Self::Kernel(k) => vec![k],
            Self::Module { module, .. } => module.fns.iter().collect(),
        }
    }
}

/// The completeness guard: list every `Stmt` variant here, in enum order (`{ .. }` for a struct-like variant, nothing
/// for a unit one). The `match` has no wildcard arm, so a variant missing from the list does not compile; a name
/// that is listed twice or is not a variant does not compile either.
macro_rules! variants {
    ($($name:ident $({ $($dots:tt)* })?),* $(,)?) => {
        /// The name of the `Stmt` variant of `st`.
        #[must_use]
        pub fn variant_name(st: &Stmt) -> &'static str {
            match st {
                $(Stmt::$name $({ $($dots)* })? => stringify!($name),)*
            }
        }

        /// Every `Stmt` variant name, in the order of the enum.
        pub const ALL: &[&str] = &[$(stringify!($name)),*];
    };
}

variants! {
    Let { .. },
    Load { .. },
    Assign { .. },
    Store { .. },
    LetGroup { .. },
    AssignGroup { .. },
    StoreAggregate { .. },
    LoadGroup { .. },
    MarkedLoad { .. },
    MarkedMaskedLoad { .. },
    MarkedStore { .. },
    AtomicLoad { .. },
    AtomicStore { .. },
    LoadLanes { .. },
    StoreLanes { .. },
    MaskedLoad { .. },
    MaskedStore { .. },
    SetPtr { .. },
    StorePtr { .. },
    PtrToInt { .. },
    PtrCompare { .. },
    If { .. },
    For { .. },
    While { .. },
    Break,
    Continue,
    Return,
    Barrier { .. },
    AtomicRmw { .. },
    AtomicRmwL2 { .. },
    AtomicCas { .. },
    AtomicCasWeak { .. },
    MulticastLoadReduce { .. },
    GridDepWait,
    GridDepLaunchDependents,
    Trap,
    Print { .. },
    Sleep { .. },
    ReadCounter { .. },
    RegisterBudget { .. },
    StreamKShare { .. },
    WorkRequest { .. },
    GridRegisters { .. },
    Assume { .. },
    LaneFact { .. },
    ScheduleHint { .. },
    Fence { .. },
    Collective { .. },
    MaskedSync { .. },
    MaskedCollective { .. },
    CollectiveTuple { .. },
    LaneShuffle { .. },
    Mma { .. },
    MatrixLoad { .. },
    MbarInit { .. },
    MbarArrive { .. },
    MbarArriveDrop { .. },
    MbarCompleteTx { .. },
    MbarWait { .. },
    MbarExpectTx { .. },
    MbarTestWait { .. },
    MbarInitFence,
    MbarInval { .. },
    MbarCluster { .. },
    MatrixStore { .. },
    TileLoad { .. },
    TileMma { .. },
    TileFill { .. },
    TileConvert { .. },
    TileAxpby { .. },
    TileShape { .. },
    TileStore { .. },
    BindlessLoad { .. },
    BindlessStore { .. },
    Sample { .. },
    ImageQuery { .. },
    SurfaceStore { .. },
    ReleaseAsyncGlobal { .. },
    MatVec { .. },
    OuterAccumulate { .. },
    ProxyFence { .. },
    ClusterProxyFence { .. },
    Wgmma { .. },
    WgmmaSparse { .. },
    WgmmaFence,
    WgmmaCommit,
    WgmmaWait { .. },
    Tcgen05Mma { .. },
    Tcgen05MmaPair { .. },
    Tcgen05Cp { .. },
    Tcgen05Shift { .. },
    MmaRawDescriptor { .. },
    Tcgen05Commit { .. },
    Tcgen05CommitMulticast { .. },
    Tcgen05Alloc { .. },
    Tcgen05Dealloc { .. },
    Tcgen05RelinquishPermit,
    Tcgen05Ld { .. },
    Tcgen05St { .. },
    Tcgen05WaitLd,
    Tcgen05WaitSt,
    Tcgen05Fence { .. },
    CopyAsync { .. },
    CopyBulk { .. },
    CopyBulkMulticast { .. },
    CopyUnpack { .. },
    CopyTensor { .. },
    CopyTensorMulticast { .. },
    PrefetchTensor { .. },
    PrefetchBulk { .. },
    Prefetch { .. },
    CopyTensorStore { .. },
    GatherTensor { .. },
    ScatterTensor { .. },
    TensorMapReplace { .. },
    TensorMapFence { .. },
    TensorMapCopyFence { .. },
    AsyncCommit,
    AsyncWait { .. },
    CopyBulkStore { .. },
    CopyBulkReduce { .. },
    CopyBulkCluster { .. },
    StoreAsyncCluster { .. },
    AsyncCopyArrive { .. },
    BulkCommit,
    BulkWait { .. },
    Call { .. },
    CallTuple { .. },
    LaunchGrid { .. },
    ExternCall { .. },
    ActiveMask { .. },
    TileBind { .. },
    TileMap { .. },
}

// ---- small constructors ----------------------------------------------------------------------------------------

fn c(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn ci(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

/// Element `index` of buffer parameter 0.
fn buf_at(index: ScalarExpr) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

/// Element 0 of buffer parameter 0.
fn buf0() -> Place {
    buf_at(u(0))
}

/// Element `index` of allocation `alloc`.
fn alloc_at(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}

fn buffer(elem: ElementKind, role: BufferRole) -> Param {
    Param::buffer("buf", elem, role, Some(1))
}

fn locals(tys: &[ElementKind]) -> Vec<LocalDecl> {
    tys.iter().copied().map(LocalDecl::scalar).collect()
}

/// A kernel computing in `compute`, with one rank-1 buffer parameter `buf` of `elem`/`role` when `buf` is given.
fn kernel(
    name: &str,
    compute: ElementKind,
    buf: Option<(ElementKind, BufferRole)>,
    locals: &[ElementKind],
    body: Vec<Stmt>,
) -> KernelFn {
    KernelFn::new(
        name,
        compute,
        buf.map(|(e, r)| buffer(e, r)).into_iter().collect(),
        self::locals(locals),
        Block(body),
    )
}

/// An `F32` kernel over one read-write `F32` buffer.
fn f32_kernel(name: &str, locals: &[ElementKind], body: Vec<Stmt>) -> KernelFn {
    kernel(name, F32, Some((F32, BufferRole::ReadWrite)), locals, body)
}

/// One block of 32 threads.
fn block32() -> LaunchShape {
    LaunchShape::new([32, 1, 1], [1, 1, 1])
}

/// One warp: 32 threads with a subgroup of 32.
fn warp() -> LaunchShape {
    block32().with_subgroup(32, 32)
}

/// One warpgroup: 128 threads, subgroups of 32.
fn warpgroup() -> LaunchShape {
    LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32)
}

fn alloc(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

/// The `Shared` 64-bit element an `mbarrier` lives in.
fn mbar_alloc() -> AllocDecl {
    alloc("bar", MemorySpace::Shared, U64, 1)
}

fn bar() -> Place {
    alloc_at(0, u(0))
}

fn on_thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(body),
        els: Block(vec![]),
    }
}

// ---- the fixtures, in the order of the enum ---------------------------------------------------------------------

/// `Let`: declare a local.
fn let_() -> KernelFn {
    f32_kernel(
        "let",
        &[F32],
        vec![Stmt::Let {
            local: 0,
            init: c(1.0),
        }],
    )
}

/// `Load`: read a buffer element into a local.
fn load() -> KernelFn {
    f32_kernel(
        "load",
        &[F32],
        vec![Stmt::Load {
            local: 0,
            place: buf0(),
        }],
    )
}

/// `Assign`: mutate a declared local.
fn assign() -> KernelFn {
    f32_kernel(
        "assign",
        &[F32],
        vec![
            Stmt::Let {
                local: 0,
                init: c(1.0),
            },
            Stmt::Assign {
                local: 0,
                value: c(2.0),
            },
        ],
    )
}

/// `Store`: write a buffer element.
fn store() -> KernelFn {
    f32_kernel(
        "store",
        &[],
        vec![Stmt::Store {
            place: buf0(),
            value: c(1.0),
        }],
    )
}

/// `MarkedLoad`: a volatile read (NVIDIA only; the interpreter refuses it).
fn marked_load() -> KernelFn {
    f32_kernel(
        "marked_load",
        &[F32],
        vec![Stmt::MarkedLoad {
            local: 0,
            place: buf0(),
            mark: AccessMark::Volatile,
        }],
    )
}

/// `MarkedMaskedLoad`: a predicated read with a cache operator (NVIDIA only; the interpreter refuses it).
fn marked_masked_load() -> KernelFn {
    f32_kernel(
        "marked_masked_load",
        &[F32],
        vec![Stmt::MarkedMaskedLoad {
            local: 0,
            place: buf0(),
            mask: u(1),
            fill: c(0.0),
            mark: AccessMark::Evict(L1Eviction::First),
        }],
    )
}

/// `MarkedStore`: a coherent write (NVIDIA only).
fn marked_store() -> KernelFn {
    f32_kernel(
        "marked_store",
        &[],
        vec![Stmt::MarkedStore {
            place: buf0(),
            value: c(1.0),
            mark: AccessMark::Coherent,
        }],
    )
}

/// `AtomicLoad`: an acquire read (NVIDIA only).
fn atomic_load() -> KernelFn {
    f32_kernel(
        "atomic_load",
        &[F32],
        vec![Stmt::AtomicLoad {
            local: 0,
            place: buf0(),
            order: MemoryOrder::Acquire,
            scope: Scope::Device,
        }],
    )
}

/// `AtomicStore`: a release write (NVIDIA only).
fn atomic_store() -> KernelFn {
    f32_kernel(
        "atomic_store",
        &[],
        vec![Stmt::AtomicStore {
            place: buf0(),
            value: c(1.0),
            order: MemoryOrder::Release,
            scope: Scope::Device,
        }],
    )
}

/// `MaskedLoad`: a predicated read with a fill value.
fn masked_load() -> KernelFn {
    f32_kernel(
        "masked_load",
        &[F32],
        vec![Stmt::MaskedLoad {
            local: 0,
            place: buf0(),
            mask: u(1),
            fill: c(0.0),
        }],
    )
}

/// `MaskedStore`: a predicated write.
fn masked_store() -> KernelFn {
    f32_kernel(
        "masked_store",
        &[],
        vec![Stmt::MaskedStore {
            place: buf0(),
            value: c(1.0),
            mask: u(1),
        }],
    )
}

/// `SetPtr`: a pointer to element 0 of the buffer, stored through.
fn set_ptr() -> KernelFn {
    let mut k = f32_kernel(
        "set_ptr",
        &[],
        vec![
            Stmt::SetPtr {
                local: 0,
                value: PtrExpr::Base {
                    base: PtrBase::Buffer(0),
                    index: u(0),
                },
            },
            Stmt::Store {
                place: Place::Ptr {
                    local: 0,
                    offset: u(0),
                },
                value: c(1.0),
            },
        ],
    );
    k.locals = vec![LocalDecl::pointer(F32, MemorySpace::Global)];
    k
}

/// `StorePtr`: a pointer stored into element 0 of a pointer array.
fn store_ptr() -> KernelFn {
    let mut k = set_ptr();
    k.name = "store_ptr".into();
    k.locals
        .push(LocalDecl::pointer_array(F32, MemorySpace::Global, 2));
    k.body.0.push(Stmt::StorePtr {
        array: 1,
        index: u(0),
        from: 0,
    });
    k
}

/// `PtrToInt`: the address of a pointer to element 0 of the buffer.
fn ptr_to_int() -> KernelFn {
    let mut k = set_ptr();
    k.name = "ptr_to_int".into();
    k.locals.push(LocalDecl::scalar(ElementKind::U64));
    k.body.0.push(Stmt::PtrToInt { local: 1, from: 0 });
    k
}

/// `PtrCompare`: whether a pointer equals itself.
fn ptr_compare() -> KernelFn {
    let mut k = set_ptr();
    k.name = "ptr_compare".into();
    k.locals.push(LocalDecl::scalar(ElementKind::Bool));
    k.body.0.push(Stmt::PtrCompare {
        local: 1,
        op: PtrCompareOp::Eq,
        lhs: 0,
        rhs: 0,
    });
    k
}

/// `If`: a branch.
fn if_() -> KernelFn {
    f32_kernel(
        "if",
        &[],
        vec![Stmt::If {
            cond: u(1),
            then: Block(vec![Stmt::Store {
                place: buf0(),
                value: c(1.0),
            }]),
            els: Block(vec![]),
        }],
    )
}

/// `For`: a counted loop.
fn for_() -> KernelFn {
    f32_kernel(
        "for",
        &[U32],
        vec![Stmt::For {
            local: 0,
            start: u(0),
            end: u(4),
            step: u(1),
            unroll: Unroll::None,
            body: Block(vec![Stmt::Store {
                place: buf_at(l(0)),
                value: c(1.0),
            }]),
        }],
    )
}

/// `While`: a conditional loop.
fn while_() -> KernelFn {
    f32_kernel(
        "while",
        &[],
        vec![Stmt::While {
            cond: u(0),
            body: Block(vec![Stmt::Store {
                place: buf0(),
                value: c(1.0),
            }]),
        }],
    )
}

/// `Break`: leave the innermost loop (the loop is the only other statement).
fn break_() -> KernelFn {
    f32_kernel(
        "break",
        &[],
        vec![Stmt::While {
            cond: u(1),
            body: Block(vec![Stmt::Break]),
        }],
    )
}

/// `Continue`: start the next pass of the innermost loop.
fn continue_() -> KernelFn {
    f32_kernel(
        "continue",
        &[U32],
        vec![Stmt::For {
            local: 0,
            start: u(0),
            end: u(2),
            step: u(1),
            unroll: Unroll::None,
            body: Block(vec![Stmt::Continue]),
        }],
    )
}

/// `Return`: leave the kernel.
fn return_() -> KernelFn {
    f32_kernel("return", &[], vec![Stmt::Return])
}

/// `Barrier`: a block barrier. Needs a launch.
fn barrier() -> KernelFn {
    f32_kernel("barrier", &[], vec![Stmt::barrier(Scope::Block)]).with_launch(block32())
}

/// `AtomicRmw`: an atomic add on a global buffer element.
fn atomic_rmw() -> KernelFn {
    f32_kernel(
        "atomic_rmw",
        &[],
        vec![Stmt::atomic_rmw(AtomicOp::Add, buf0(), c(1.0))],
    )
    .with_launch(block32())
}

/// `AtomicRmwL2`: an atomic add on a global buffer element with an L2 eviction priority (NVIDIA only).
fn atomic_rmw_l2() -> KernelFn {
    f32_kernel(
        "atomic_rmw_l2",
        &[],
        vec![Stmt::AtomicRmwL2 {
            op: AtomicOp::Add,
            place: buf0(),
            value: c(1.0),
            old: None,
            order: MemoryOrder::Relaxed,
            scope: Scope::Device,
            l2: L2Hint::Priority(L2Eviction::Last),
        }],
    )
    .with_launch(block32())
}

/// `AtomicCas`: a compare-and-exchange on an integer buffer element.
fn atomic_cas() -> KernelFn {
    kernel(
        "atomic_cas",
        I32,
        Some((I32, BufferRole::ReadWrite)),
        &[I32],
        vec![Stmt::AtomicCas {
            place: buf0(),
            expected: ci(0),
            desired: ci(1),
            old: Some(0),
            order: MemoryOrder::Relaxed,
            scope: Scope::Device,
        }],
    )
    .with_launch(block32())
}

/// `AtomicCasWeak`: a compare-and-exchange that may fail spuriously, with the flag saying whether it stored.
fn atomic_cas_weak() -> KernelFn {
    kernel(
        "atomic_cas_weak",
        I32,
        Some((I32, BufferRole::ReadWrite)),
        &[I32, ElementKind::Bool],
        vec![Stmt::AtomicCasWeak {
            place: buf0(),
            expected: ci(0),
            desired: ci(1),
            old: Some(0),
            stored: 1,
            order: MemoryOrder::Relaxed,
            failure: MemoryOrder::Relaxed,
            scope: Scope::Device,
        }],
    )
    .with_launch(block32())
}

/// `MulticastLoadReduce`: a reducing read over every device's copy. Needs a launch of several devices.
fn multicast_load_reduce() -> KernelFn {
    f32_kernel(
        "multicast_load_reduce",
        &[F32],
        vec![Stmt::MulticastLoadReduce {
            local: 0,
            place: Place::Multicast {
                buffer: 0,
                coords: vec![u(0)],
            },
            op: AtomicOp::Add,
            order: MemoryOrder::Relaxed,
        }],
    )
    .with_launch(block32().with_devices(2))
}

/// `GridDepWait`: `griddepcontrol.wait`.
fn grid_dep_wait() -> KernelFn {
    f32_kernel("grid_dep_wait", &[], vec![Stmt::GridDepWait]).with_launch(block32())
}

/// `GridDepLaunchDependents`: `griddepcontrol.launch_dependents`.
fn grid_dep_launch_dependents() -> KernelFn {
    f32_kernel(
        "grid_dep_launch_dependents",
        &[],
        vec![Stmt::GridDepLaunchDependents],
    )
    .with_launch(block32())
}

/// `Trap`: under a condition no thread meets, so the oracle does not trap.
fn trap() -> KernelFn {
    f32_kernel(
        "trap",
        &[],
        vec![Stmt::If {
            cond: u(0),
            then: Block(vec![Stmt::Trap]),
            els: Block(vec![]),
        }],
    )
    .with_launch(block32())
}

/// `BindlessLoad`: each thread reads its element through the one-entry table.
fn bindless_load() -> KernelFn {
    f32_kernel(
        "bindless_load",
        &[F32],
        vec![Stmt::BindlessLoad {
            local: 0,
            table: vec![0],
            handle: ScalarExpr::ConstInt(0, ElementKind::U32),
            coords: vec![tid()],
            nonuniform: false,
        }],
    )
    .with_launch(block32())
}

/// `BindlessStore`: each thread writes its element through the one-entry table.
fn bindless_store() -> KernelFn {
    f32_kernel(
        "bindless_store",
        &[],
        vec![Stmt::BindlessStore {
            table: vec![0],
            handle: ScalarExpr::ConstInt(0, ElementKind::U32),
            coords: vec![tid()],
            value: c(1.0),
            nonuniform: false,
        }],
    )
    .with_launch(block32())
}

/// `Sample`: a nearest read of a one-texel buffer.
fn sample() -> KernelFn {
    kernel(
        "sample",
        F32,
        Some((F32, BufferRole::Read)),
        &[F32],
        vec![Stmt::Sample {
            local: 0,
            buffer: 0,
            coords: vec![ScalarExpr::Const(0.5)],
            filter: SampleFilter::Nearest,
            address: SampleAddress::Clamp,
            layer: None,
        }],
    )
    .with_launch(block32())
}

/// `SurfaceStore`: one element to a one-dimensional surface (NVIDIA only; the interpreter refuses it).
fn surface_store() -> KernelFn {
    f32_kernel(
        "surface_store",
        &[],
        vec![Stmt::SurfaceStore {
            buffer: 0,
            coords: vec![u(0)],
            layer: None,
            value: vec![c(1.0)],
            boundary: SurfaceBoundary::Clamp,
        }],
    )
}

/// `ReleaseAsyncGlobal`: an asynchronous add with release ordering to a global buffer element (NVIDIA only; the interpreter
/// refuses it).
fn release_async_global() -> KernelFn {
    kernel(
        "release_async_global",
        I32,
        Some((I32, BufferRole::ReadWrite)),
        &[],
        vec![Stmt::ReleaseAsyncGlobal {
            kind: ReleaseAsyncKind::Add,
            place: buf0(),
            value: vec![ScalarExpr::ConstInt(1, I32)],
            scope: Scope::Device,
        }],
    )
}

/// `ImageQuery`: the size of a one-dimensional image.
fn image_query() -> KernelFn {
    kernel(
        "image_query",
        F32,
        Some((F32, BufferRole::Read)),
        &[U32],
        vec![Stmt::ImageQuery {
            local: 0,
            buffer: 0,
            query: ImageQueryKind::Size(0),
        }],
    )
    .with_launch(block32())
}

/// `MatVec`: a 1x1 product into the thread's own element.
fn mat_vec() -> KernelFn {
    f32_kernel(
        "mat_vec",
        &[],
        vec![Stmt::MatVec {
            out: buf_at(tid()),
            matrix: buf_at(tid()),
            input: buf_at(tid()),
            bias: None,
            rows: 1,
            cols: 1,
        }],
    )
    .with_launch(block32())
}

/// `OuterAccumulate`: every thread adds a 1x1 product into element 0, atomically.
fn outer_accumulate() -> KernelFn {
    f32_kernel(
        "outer_accumulate",
        &[],
        vec![Stmt::OuterAccumulate {
            matrix: buf0(),
            row: buf_at(u(1)),
            col: buf_at(u(1)),
            rows: 1,
            cols: 1,
        }],
    )
    .with_launch(block32())
}

/// `Print`: literal text and the thread index.
fn print() -> KernelFn {
    f32_kernel(
        "print",
        &[],
        vec![Stmt::Print {
            parts: vec![PrintPart::Text("tid=".into()), PrintPart::Value(tid())],
        }],
    )
    .with_launch(block32())
}

/// A kernel with one group, `pair`, of two `U32` locals.
fn pair_kernel(name: &str, body: Vec<Stmt>) -> KernelFn {
    let kind = GroupKind::Struct {
        field_names: vec!["x".into(), "y".into()],
    };
    f32_kernel(name, &[U32, U32], body).with_group(LocalGroup::new("pair", kind, vec![0, 1]))
}

fn pair(x: i64, y: i64) -> ScalarExpr {
    ScalarExpr::Aggregate(vec![u(x), u(y)])
}

/// `LetGroup`: declares both locals of the group.
fn let_group() -> KernelFn {
    let value = pair(1, 2);
    pair_kernel("let_group", vec![Stmt::LetGroup { group: 0, value }])
}

/// `AssignGroup`: a declared group is replaced.
fn assign_group() -> KernelFn {
    let value = pair(1, 2);
    pair_kernel(
        "assign_group",
        vec![
            Stmt::LetGroup { group: 0, value },
            Stmt::AssignGroup {
                group: 0,
                value: pair(3, 4),
            },
        ],
    )
}

/// `StoreAggregate`: two `U32` members written to the buffer.
fn store_aggregate() -> KernelFn {
    f32_kernel(
        "store_aggregate",
        &[],
        vec![Stmt::StoreAggregate {
            buffer: 0,
            byte_offset: u(0),
            members: vec![AggregateMember::new(0, U32), AggregateMember::new(4, U32)],
            value: pair(1, 2),
        }],
    )
}

/// `LoadGroup`: both locals of the group read from the buffer.
fn load_group() -> KernelFn {
    pair_kernel(
        "load_group",
        vec![Stmt::LoadGroup {
            group: 0,
            buffer: 0,
            byte_offset: u(0),
            members: vec![AggregateMember::new(0, U32), AggregateMember::new(4, U32)],
        }],
    )
}

/// A kernel whose only local is a packed one of four `F32` lanes.
fn lanes_kernel(name: &str, body: Vec<Stmt>) -> KernelFn {
    let mut k = f32_kernel(name, &[], body);
    k.locals = vec![LocalDecl::packed(F32, 4)];
    k
}

/// `LoadLanes`: four elements two apart.
fn load_lanes() -> KernelFn {
    lanes_kernel(
        "load_lanes",
        vec![Stmt::LoadLanes {
            local: 0,
            place: buf0(),
            stride: u(2),
            mask: None,
            fill: None,
        }],
    )
}

/// `StoreLanes`: four lanes loaded and stored back two apart.
fn store_lanes() -> KernelFn {
    lanes_kernel(
        "store_lanes",
        vec![
            Stmt::Load {
                local: 0,
                place: buf0(),
            },
            Stmt::StoreLanes {
                place: buf0(),
                value: 0,
                stride: u(2),
                mask: None,
            },
        ],
    )
}

/// `Sleep`: each thread asks to pause for its own index in nanoseconds.
fn sleep() -> KernelFn {
    f32_kernel("sleep", &[], vec![Stmt::Sleep { nanos: tid() }]).with_launch(block32())
}

/// `ReadCounter`: each thread reads the id of its multiprocessor.
fn read_counter() -> KernelFn {
    f32_kernel(
        "read_counter",
        &[ElementKind::U32],
        vec![Stmt::ReadCounter {
            counter: HardwareCounter::SmId,
            result: 0,
        }],
    )
    .with_launch(block32())
}

/// `RegisterBudget`: one warpgroup states its registers per thread.
fn register_budget() -> KernelFn {
    f32_kernel(
        "register_budget",
        &[],
        vec![Stmt::RegisterBudget {
            regs_per_thread: vec![64],
        }],
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

/// `StreamKShare`: each block reads its share of 7 tiles of 16 steps.
fn stream_k_share() -> KernelFn {
    f32_kernel(
        "stream_k_share",
        &[ElementKind::U32, ElementKind::U32],
        vec![Stmt::StreamKShare {
            tiles: u(7),
            iters_per_tile: u(16),
            first: 0,
            count: 1,
        }],
    )
    .with_launch(block32())
}

/// `WorkRequest`: the block asks to take over a block that has not started.
fn work_request() -> KernelFn {
    f32_kernel(
        "work_request",
        &[ElementKind::U32; 4],
        vec![Stmt::WorkRequest {
            granted: 0,
            block: [1, 2, 3],
        }],
    )
    .with_launch(block32())
}

/// `GridRegisters`: the block asks the grid's pool for 64 more registers per thread.
fn grid_registers() -> KernelFn {
    f32_kernel(
        "grid_registers",
        &[ElementKind::U32],
        vec![Stmt::GridRegisters {
            op: GridRegisterOp::Take { granted: 0 },
            regs_per_thread: 64,
        }],
    )
    .with_launch(block32())
}

/// `LaneFact`: neighbouring lanes of each run of four hold consecutive values (a lane index, so the fact holds).
fn lane_fact() -> KernelFn {
    f32_kernel(
        "lane_fact",
        &[],
        vec![Stmt::LaneFact {
            value: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
            group: 4,
            relation: LaneRelation::Contiguous,
        }],
    )
    .with_launch(warp())
}

/// `Assume`: a value fact that holds (a thread index is below 32), so the oracle does not trap.
fn assume() -> KernelFn {
    f32_kernel(
        "assume",
        &[],
        vec![Stmt::Assume {
            cond: ScalarExpr::Binary(
                BinaryOp::CmpLt,
                Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                Box::new(ScalarExpr::ConstInt(32, ElementKind::U32)),
            ),
        }],
    )
    .with_launch(block32())
}

/// `ScheduleHint`: a scheduling hint with no meaning, so the oracle runs the kernel as if it were absent.
fn schedule_hint() -> KernelFn {
    f32_kernel(
        "schedule_hint",
        &[],
        vec![
            Stmt::ScheduleHint {
                hint: crate::kernel::ScheduleHint::Barrier { mask: 0 },
            },
            Stmt::ScheduleHint {
                hint: crate::kernel::ScheduleHint::GroupBarrier {
                    mask: 0x7f,
                    size: 2,
                    id: 0,
                },
            },
        ],
    )
}

/// `Fence`: a block-scope acquire-release fence.
fn fence() -> KernelFn {
    f32_kernel(
        "fence",
        &[],
        vec![Stmt::Fence {
            scope: Scope::Block,
            order: MemoryOrder::AcqRel,
        }],
    )
    .with_launch(block32())
}

/// `Collective`: a subgroup sum. Needs a warp launch.
fn collective() -> KernelFn {
    f32_kernel(
        "collective",
        &[F32, F32],
        vec![
            Stmt::Let {
                local: 0,
                init: c(1.0),
            },
            Stmt::Collective {
                kind: CollectiveKind::Reduce(ReduceOp::Sum),
                value: l(0),
                result: 1,
                scope: Scope::Subgroup,
            },
        ],
    )
    .with_launch(warp())
}

/// `MaskedSync`: the even lanes of a warp wait for each other. Only an NVIDIA emitter lowers it.
fn masked_sync() -> KernelFn {
    f32_kernel(
        "masked_sync",
        &[],
        vec![Stmt::MaskedSync {
            members: u(0x5555_5555),
        }],
    )
    .with_launch(warp())
}

/// `MaskedCollective`: a sum over the even lanes of a warp. Only an NVIDIA emitter lowers it.
fn masked_collective() -> KernelFn {
    f32_kernel(
        "masked_collective",
        &[F32, F32],
        vec![
            Stmt::Let {
                local: 0,
                init: c(1.0),
            },
            Stmt::MaskedCollective {
                kind: CollectiveKind::Reduce(ReduceOp::Sum),
                value: l(0),
                result: 1,
                members: u(0x5555_5555),
            },
        ],
    )
    .with_launch(warp())
}

/// `LaneShuffle`: one thread swaps two values.
fn lane_shuffle() -> KernelFn {
    f32_kernel(
        "lane_shuffle",
        &[F32, F32],
        vec![
            Stmt::LaneShuffle {
                values: vec![c(1.0), c(2.0)],
                lanes: vec![1, 0],
                results: vec![0, 1],
            },
            Stmt::Store {
                place: buf0(),
                value: l(0),
            },
        ],
    )
}

/// `CollectiveTuple`: a block reduce of a `(F32, F32)` state with a module function. Needs a module.
fn collective_tuple() -> Fixture {
    // `pair_sum(a0, a1, b0, b1) -> (a0 + b0, a1 + b1)`: locals 0..=3 the parameters, 4 and 5 the results.
    let combine = KernelFn::new(
        "pair_sum",
        F32,
        vec![
            Param::scalar("a0", F32, 0),
            Param::scalar("a1", F32, 1),
            Param::scalar("b0", F32, 2),
            Param::scalar("b1", F32, 3),
        ],
        locals(&[F32; 6]),
        Block(vec![
            Stmt::Let {
                local: 4,
                init: add(l(0), l(2)),
            },
            Stmt::Let {
                local: 5,
                init: add(l(1), l(3)),
            },
        ]),
    )
    .with_result(4)
    .with_results([5]);
    let entry = f32_kernel(
        "collective_tuple",
        &[F32; 4],
        vec![
            Stmt::Let {
                local: 0,
                init: c(1.0),
            },
            Stmt::Let {
                local: 1,
                init: c(2.0),
            },
            Stmt::CollectiveTuple {
                kind: CollectiveKind::ReduceWith { combine: 1 },
                values: vec![l(0), l(1)],
                results: vec![2, 3],
                scope: Scope::Block,
            },
        ],
    )
    .with_launch(block32());
    Fixture::Module {
        module: Module::new(vec![entry, combine]),
        entry: 0,
    }
}

/// `Mma`: an `m16n8k16` f16 -> f32 warp MMA on `Private` fragments. Needs a warp launch and the atom's fragments.
fn mma() -> KernelFn {
    let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
    let len = |which| atom.values(which);
    f32_kernel(
        "mma",
        &[],
        vec![Stmt::Mma {
            atom: atom.clone(),
            a: 0,
            b: 1,
            c: 2,
            d: 3,
            extra: vec![],
        }],
    )
    .with_launch(warp())
    .with_allocs(vec![
        alloc("a", MemorySpace::Private, F16, len(0)),
        alloc("b", MemorySpace::Private, F16, len(1)),
        alloc("c", MemorySpace::Private, F32, len(2)),
        alloc("d", MemorySpace::Private, F32, len(2)),
    ])
}

/// `MatrixLoad`: `ldmatrix` of one 8 x 8 tile of `F16`. Needs a warp launch and a `Shared` tile.
fn matrix_load() -> KernelFn {
    f32_kernel(
        "matrix_load",
        &[],
        vec![Stmt::MatrixLoad {
            count: 1,
            trans: false,
            src: alloc_at(0, mul(tid(), u(8))),
            dst: 1,
        }],
    )
    .with_launch(warp())
    .with_allocs(vec![
        alloc("tile", MemorySpace::Shared, F16, 64),
        alloc("frag", MemorySpace::Private, F16, 2),
    ])
}

/// `MbarInit`: initialise an `mbarrier`. Needs a `Shared` 64-bit element.
fn mbar_init() -> KernelFn {
    f32_kernel(
        "mbar_init",
        &[],
        vec![Stmt::MbarInit {
            bar: bar(),
            count: u(1),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MbarArriveDrop`: arrive at an `mbarrier` and leave it. Needs a `Shared` 64-bit element.
fn mbar_arrive_drop() -> KernelFn {
    f32_kernel(
        "mbar_arrive_drop",
        &[],
        vec![Stmt::MbarArriveDrop { bar: bar() }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MbarArrive`: arrive at an `mbarrier`. Needs a `Shared` 64-bit element.
fn mbar_arrive() -> KernelFn {
    f32_kernel(
        "mbar_arrive",
        &[],
        vec![Stmt::MbarArrive {
            bar: bar(),
            tx: None,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MbarCompleteTx`: complete bytes of the transaction count. Needs a `Shared` 64-bit element.
fn mbar_complete_tx() -> KernelFn {
    f32_kernel(
        "mbar_complete_tx",
        &[],
        vec![Stmt::MbarCompleteTx {
            bar: bar(),
            bytes: u(4),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MbarExpectTx`: add to the transaction count. Needs a `Shared` 64-bit element.
fn mbar_expect_tx() -> KernelFn {
    f32_kernel(
        "mbar_expect_tx",
        &[],
        vec![Stmt::MbarExpectTx {
            bar: bar(),
            bytes: u(4),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MbarTestWait`: ask whether a phase has completed. Needs a `Shared` 64-bit element and a `Bool` local.
fn mbar_test_wait() -> KernelFn {
    let mut k = f32_kernel(
        "mbar_test_wait",
        &[],
        vec![Stmt::MbarTestWait {
            bar: bar(),
            parity: u(0),
            result: 0,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()]);
    k.locals = vec![LocalDecl::scalar(ElementKind::Bool)];
    k
}

/// `MbarInval`: invalidate an initialised `mbarrier`.
fn mbar_inval() -> KernelFn {
    f32_kernel("mbar_inval", &[], vec![Stmt::MbarInval { bar: bar() }])
        .with_launch(block32())
        .with_allocs(vec![mbar_alloc()])
}

/// `MbarInitFence`: publish initialised `mbarrier`s to the cluster.
fn mbar_init_fence() -> KernelFn {
    f32_kernel("mbar_init_fence", &[], vec![Stmt::MbarInitFence])
        .with_launch(block32())
        .with_allocs(vec![mbar_alloc()])
}

/// `MbarWait`: wait for a phase of an `mbarrier`. Needs a `Shared` 64-bit element.
fn mbar_wait() -> KernelFn {
    f32_kernel(
        "mbar_wait",
        &[],
        vec![Stmt::MbarWait {
            bar: bar(),
            parity: u(0),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()])
}

/// `MatrixStore`: `stmatrix` of one 8 x 8 tile of `F16`. Needs a warp launch and a `Shared` tile.
fn matrix_store() -> KernelFn {
    f32_kernel(
        "matrix_store",
        &[],
        vec![Stmt::MatrixStore {
            count: 1,
            trans: false,
            dst: alloc_at(0, mul(tid(), u(8))),
            src: 1,
        }],
    )
    .with_launch(warp())
    .with_allocs(vec![
        alloc("tile", MemorySpace::Shared, F16, 64),
        alloc("frag", MemorySpace::Private, F16, 2),
    ])
}

/// A 2 x 2 `F32` opaque tile (ROADMAP T2).
fn tile(name: &str) -> AllocDecl {
    AllocDecl::tile(name, F32, 2, 2)
}

/// The tile statements' kernel: launch, a tile `0`, a `Shared` `F32` array `1` and the tiles `2..4` for an MMA.
fn tile_kernel(name: &str, body: Vec<Stmt>) -> KernelFn {
    f32_kernel(name, &[], body)
        .with_launch(warp())
        .with_allocs(vec![
            tile("t"),
            alloc("s", MemorySpace::Shared, F32, 16),
            tile("a"),
            tile("b"),
        ])
}

/// `TileLoad`: read a 2 x 2 tile from a `Shared` array with a row stride of 4. Needs a launch and a `Tile` allocation.
fn tile_load() -> KernelFn {
    tile_kernel(
        "tile_load",
        vec![Stmt::TileLoad {
            d: 0,
            src: alloc_at(1, u(0)),
            elements_per_row: u(4),
            origin: [u(0), u(0)],
            transpose: false,
        }],
    )
}

/// `TileMma`: `t = a * b + t` over 2 x 2 `F32` tiles.
fn tile_mma() -> KernelFn {
    tile_kernel(
        "tile_mma",
        vec![Stmt::TileMma {
            d: 0,
            a: 2,
            b: 3,
            c: 0,
        }],
    )
}

/// `TileFill`: set every element of a tile.
fn tile_fill() -> KernelFn {
    tile_kernel(
        "tile_fill",
        vec![Stmt::TileFill {
            d: 0,
            value: c(1.0),
        }],
    )
}

/// `TileConvert`: fill one tile and convert it into another.
fn tile_convert() -> KernelFn {
    tile_kernel(
        "tile_convert",
        vec![
            Stmt::TileFill {
                d: 2,
                value: c(1.0),
            },
            Stmt::TileConvert { d: 0, a: 2 },
        ],
    )
}

/// `TileAxpby`: fill two tiles and add one, scaled, to the other.
fn tile_axpby() -> KernelFn {
    tile_kernel(
        "tile_axpby",
        vec![
            Stmt::TileFill {
                d: 0,
                value: c(1.0),
            },
            Stmt::TileFill {
                d: 2,
                value: c(2.0),
            },
            Stmt::TileAxpby {
                d: 0,
                x: 2,
                alpha: c(3.0),
                beta: c(0.5),
            },
        ],
    )
}

/// `TileShape`: fill one tile and flip it into another.
fn tile_shape_op() -> KernelFn {
    tile_kernel(
        "tile_shape",
        vec![
            Stmt::TileFill {
                d: 2,
                value: c(1.0),
            },
            Stmt::TileShape {
                d: 0,
                op: TileShapeOp::Flip { a: 2, axis: 0 },
            },
        ],
    )
}

/// `TileStore`: write a 2 x 2 tile to a `Shared` array with a row stride of 4.
fn tile_store() -> KernelFn {
    tile_kernel(
        "tile_store",
        vec![Stmt::TileStore {
            a: 0,
            dst: alloc_at(1, u(0)),
            elements_per_row: u(4),
            origin: [u(0), u(0)],
            transpose: false,
        }],
    )
}

/// `ProxyFence`: `fence.proxy.async.shared::cta`.
fn proxy_fence() -> KernelFn {
    f32_kernel(
        "proxy_fence",
        &[],
        vec![Stmt::ProxyFence {
            space: MemorySpace::Shared,
        }],
    )
    .with_launch(block32())
}

/// `ClusterProxyFence`: the release side. Only an NVIDIA emitter lowers it.
fn cluster_proxy_fence() -> KernelFn {
    let mut k = f32_kernel(
        "cluster_proxy_fence",
        &[],
        vec![Stmt::ClusterProxyFence { acquire: false }],
    )
    .with_launch(block32());
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `Wgmma`: an `m64n8k16` `Bf16` -> `F32` warpgroup MMA with row-major (oracle-only) operand layouts. Needs a
/// 128-thread launch, `Shared` tiles and a `Private` fragment.
fn wgmma() -> KernelFn {
    f32_kernel(
        "wgmma",
        &[],
        vec![
            Stmt::WgmmaFence,
            Stmt::Wgmma {
                n: 8,
                ab: BF16,
                acc: F32,
                a: alloc_at(0, u(0)),
                b: alloc_at(1, u(0)),
                d: 2,
                scale_d: u(0),
                a_layout: OperandLayout::RowMajor,
                b_layout: OperandLayout::RowMajor,
                a_regs: None,
                b_ty: None,
                satfinite: false,
            },
        ],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("a", MemorySpace::Shared, BF16, 64 * 16),
        alloc("b", MemorySpace::Shared, BF16, 8 * 16),
        alloc("d", MemorySpace::Private, F32, 4),
    ])
}

/// `WgmmaSparse`: the `m64n8k32` `Bf16` -> `F32` sparse warpgroup MMA, `A` packed `64 x 16` and `B` `8 x 32`, both
/// K-major `Canonical`. Needs a 128-thread launch, `Shared` tiles and a `Private` fragment. Only an NVIDIA emitter lowers
/// it.
fn wgmma_sparse() -> KernelFn {
    let tile = |lbo, sbo| OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(lbo),
        sbo,
    };
    let mut k = wgmma();
    let Some(mut op) = k.body.0.pop() else {
        unreachable!("wgmma ends with its Wgmma");
    };
    if let Stmt::Wgmma {
        a_layout, b_layout, ..
    } = &mut op
    {
        *a_layout = tile(128, 256);
        *b_layout = tile(128, 512);
    }
    k.body.0.push(Stmt::WgmmaSparse {
        op: Box::new(op),
        meta: u(0x4444_4444),
        sel: 0,
    });
    k.allocs[1] = alloc("b", MemorySpace::Shared, BF16, 8 * 32);
    k.name = "wgmma_sparse".into();
    k
}

/// `WgmmaFence`: `wgmma.fence`. Needs a 128-thread launch.
fn wgmma_fence() -> KernelFn {
    f32_kernel("wgmma_fence", &[], vec![Stmt::WgmmaFence]).with_launch(warpgroup())
}

/// `WgmmaCommit`: `wgmma.commit_group`. Needs a 128-thread launch.
fn wgmma_commit() -> KernelFn {
    f32_kernel("wgmma_commit", &[], vec![Stmt::WgmmaCommit]).with_launch(warpgroup())
}

/// `WgmmaWait`: `wgmma.wait_group`. Needs a 128-thread launch.
fn wgmma_wait() -> KernelFn {
    f32_kernel("wgmma_wait", &[], vec![Stmt::WgmmaWait { pending: 0 }]).with_launch(warpgroup())
}

/// `Tcgen05Mma`: an `n = 8` `tcgen05.mma` into tensor memory, issued by thread 0. Needs `Shared` tiles, a `Tensor`
/// allocation and row-major (oracle-only) operand layouts.
fn tcgen05_mma() -> KernelFn {
    f32_kernel(
        "tcgen05_mma",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Mma {
            n: 8,
            ab: BF16,
            acc: F32,
            a: alloc_at(0, u(0)),
            b: alloc_at(1, u(0)),
            d: 2,
            d_col: u(0),
            scale_d: u(0),
            a_layout: OperandLayout::RowMajor,
            b_layout: OperandLayout::RowMajor,
            m: 128,
            d_lane: 0,
            b_ty: None,
            negate_a: false,
            negate_b: false,
            disable_output_lane: [0; 4],
            block_scale: None,
            a_tmem: None,
            collector_a: None,
        }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("a", MemorySpace::Shared, BF16, 128 * 16),
        alloc("b", MemorySpace::Shared, BF16, 8 * 16),
        alloc("tmem", MemorySpace::Tensor, F32, 128 * 8),
    ])
}

/// `MmaRawDescriptor`: the `Tcgen05Mma` of [`tcgen05_mma`] with a descriptor word for each operand. Only an NVIDIA emitter
/// lowers it.
fn mma_raw_descriptor() -> KernelFn {
    let mut k = tcgen05_mma();
    let Stmt::If { then, .. } = &mut k.body.0[0] else {
        unreachable!("tcgen05_mma runs on thread 0");
    };
    let op = then.0.remove(0);
    let word = |v| ScalarExpr::ConstInt(v, unpopped_vocab::ElementKind::U64);
    then.0.push(Stmt::MmaRawDescriptor {
        op: Box::new(op),
        a_desc: Some(word(0)),
        b_desc: Some(word(0)),
    });
    k.name = "mma_raw_descriptor".into();
    k
}

/// `Tcgen05MmaPair`: the two-block product at its smallest shape (`m = 128`, `n = 16`), issued by thread 0 of each
/// block of a two-block cluster. Only an NVIDIA emitter lowers it.
fn tcgen05_mma_pair() -> KernelFn {
    let mut k = f32_kernel(
        "tcgen05_mma_pair",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05MmaPair {
            n: 16,
            m: 128,
            ab: BF16,
            b_ty: None,
            acc: F32,
            a: alloc_at(0, u(0)),
            b: alloc_at(1, u(0)),
            d: 2,
            d_col: u(0),
            scale_d: u(0),
            a_layout: OperandLayout::RowMajor,
            b_layout: OperandLayout::RowMajor,
            negate_a: false,
            negate_b: false,
            a_tmem: None,
            block_scale: None,
            disable_output_lane: [0; 8],
        }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("a", MemorySpace::Shared, BF16, 64 * 16),
        alloc("b", MemorySpace::Shared, BF16, 8 * 16),
        alloc("tmem", MemorySpace::Tensor, F32, 128 * 8),
    ]);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `Tcgen05Cp`: `tcgen05.cp.cta_group::1.128x128b` from a `Shared` source into tensor memory, issued by thread 0. Only
/// an NVIDIA emitter lowers it.
fn tcgen05_cp() -> KernelFn {
    f32_kernel(
        "tcgen05_cp",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Cp {
            shape: Tcgen05CpShape::L128B128,
            unpack: None,
            src: alloc_at(0, u(0)),
            layout: OperandLayout::Canonical {
                major: Major::K,
                swizzle: Swizzle::None,
                lbo: Some(16),
                sbo: 128,
            },
            d: 1,
            d_col: u(0),
            two_block: false,
        }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("source", MemorySpace::Shared, F32, 512),
        alloc("tmem", MemorySpace::Tensor, F32, 128 * 32),
    ])
}

/// `Tcgen05Commit`: `tcgen05.commit` onto an `mbarrier`. Needs a `Shared` 64-bit element.
fn tcgen05_commit() -> KernelFn {
    f32_kernel(
        "tcgen05_commit",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Commit { bar: bar() }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![mbar_alloc()])
}

/// `Tcgen05CommitMulticast`: `tcgen05.commit.multicast::cluster::16b` to both blocks of a two-block cluster. Only an
/// NVIDIA emitter lowers it.
fn tcgen05_commit_multicast() -> KernelFn {
    let mut k = f32_kernel(
        "tcgen05_commit_multicast",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05CommitMulticast {
            bar: bar(),
            cta_mask: u(3),
            mask32: false,
        }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![mbar_alloc()]);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `Tcgen05Ld`: `tcgen05.ld.32x32b` of 8 columns. Needs a `Tensor` allocation.
fn tcgen05_ld() -> KernelFn {
    f32_kernel(
        "tcgen05_ld",
        &[],
        vec![Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: 8,
            dst: 1,
            shape: TmemShape::default(),
            red: None,
            compress: None,
            pack: false,
        }],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("tmem", MemorySpace::Tensor, F32, 128 * 8),
        alloc("frag", MemorySpace::Private, F32, 8),
    ])
}

/// `Tcgen05WaitLd`: `tcgen05.wait::ld`.
fn tcgen05_wait_ld() -> KernelFn {
    f32_kernel("tcgen05_wait_ld", &[], vec![Stmt::Tcgen05WaitLd]).with_launch(warpgroup())
}

/// `Tcgen05Fence`: `tcgen05.fence::after_thread_sync`.
fn tcgen05_fence() -> KernelFn {
    f32_kernel(
        "tcgen05_fence",
        &[],
        vec![Stmt::Tcgen05Fence { after: true }],
    )
    .with_launch(warpgroup())
}

/// `Tcgen05WaitSt`: `tcgen05.wait::st`.
fn tcgen05_wait_st() -> KernelFn {
    f32_kernel("tcgen05_wait_st", &[], vec![Stmt::Tcgen05WaitSt]).with_launch(warpgroup())
}

/// `Tcgen05St`: `tcgen05.st.32x32b` of 8 columns, from a `Private` fragment.
fn tcgen05_st() -> KernelFn {
    f32_kernel(
        "tcgen05_st",
        &[],
        vec![Stmt::Tcgen05St {
            dst: 0,
            col: u(0),
            count: 8,
            src: 1,
            shape: TmemShape::default(),
            pack: false,
        }],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![
        alloc("tmem", MemorySpace::Tensor, F32, 128 * 8),
        alloc("frag", MemorySpace::Private, F32, 8),
    ])
}

/// `Tcgen05Shift`: `tcgen05.shift.down.cta_group::1` on the first 32 lanes, issued by thread 0.
fn tcgen05_shift() -> KernelFn {
    f32_kernel(
        "tcgen05_shift",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Shift {
            d: 0,
            lane: u(0),
            col: u(0),
            two_block: false,
        }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![alloc("tmem", MemorySpace::Tensor, F32, 128 * 8)])
}

/// `CopyAsync`: a 16-byte `cp.async` from a buffer into `Shared`.
fn copy_async() -> KernelFn {
    kernel(
        "copy_async",
        F32,
        Some((F32, BufferRole::Read)),
        &[],
        vec![Stmt::CopyAsync {
            dst: alloc_at(0, u(0)),
            src: buf0(),
            elems: 4,
            valid: None,
            cache: CacheHint::Auto,
            l2_prefetch: None,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![alloc("dst", MemorySpace::Shared, F32, 4)])
}

/// `CopyBulk`: a 16-byte bulk copy from a buffer into `Shared`, completing on an `mbarrier`.
fn copy_bulk() -> KernelFn {
    kernel(
        "copy_bulk",
        F32,
        Some((F32, BufferRole::Read)),
        &[],
        vec![Stmt::CopyBulk {
            dst: alloc_at(0, u(0)),
            src: buf0(),
            elems: 4,
            bar: alloc_at(1, u(0)),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `CopyBulkMulticast`: [`copy_bulk`] to both blocks of a two-block cluster. Only an NVIDIA emitter lowers it.
fn copy_bulk_multicast() -> KernelFn {
    let mut k = kernel(
        "copy_bulk_multicast",
        F32,
        Some((F32, BufferRole::Read)),
        &[],
        vec![Stmt::CopyBulkMulticast {
            dst: alloc_at(0, u(0)),
            src: buf0(),
            elems: 4,
            bar: alloc_at(1, u(0)),
            cta_mask: u(3),
            mask32: false,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ]);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `MbarCluster`: an arrival on the barrier of the other block of a two-block cluster. Only an NVIDIA emitter lowers it.
fn mbar_cluster() -> KernelFn {
    let mut k = f32_kernel(
        "mbar_cluster",
        &[],
        vec![on_thread0(vec![Stmt::MbarCluster {
            bar: bar(),
            op: MbarClusterOp::Arrive { tx: None },
            target: MbarClusterTarget::Block(u(1)),
        }])],
    )
    .with_launch(block32())
    .with_allocs(vec![mbar_alloc()]);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `CopyTensor`: one 1-D tile of buffer 0 into `Shared`, shaped by the tensor map in buffer 1. Only an NVIDIA emitter
/// lowers it.
fn copy_tensor() -> KernelFn {
    with_tensor_map(
        "copy_tensor",
        vec![on_thread0(vec![Stmt::CopyTensor {
            dst: alloc_at(0, u(0)),
            src: 0,
            map: tensor_map_at_0(),
            coords: vec![u(0)],
            bar: alloc_at(1, u(0)),
            im2col_offsets: vec![],
            l2: Some(L2Eviction::Last.into()),
        }])],
    )
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `CopyTensorMulticast`: [`copy_tensor`] to both blocks of a two-block cluster. Only an NVIDIA emitter lowers it.
fn copy_tensor_multicast() -> KernelFn {
    let mut k = with_tensor_map(
        "copy_tensor_multicast",
        vec![on_thread0(vec![Stmt::CopyTensorMulticast {
            dst: alloc_at(0, u(0)),
            src: 0,
            map: tensor_map_at_0(),
            coords: vec![u(0)],
            bar: alloc_at(1, u(0)),
            im2col_offsets: vec![],
            l2: None,
            cta_mask: u(3),
            mask32: false,
        }])],
    )
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ]);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.with_cluster([2, 1, 1])
    });
    k
}

/// `PrefetchTensor`: the same tile, brought into L2. Only an NVIDIA emitter lowers it.
fn prefetch_tensor() -> KernelFn {
    with_tensor_map(
        "prefetch_tensor",
        vec![on_thread0(vec![Stmt::PrefetchTensor {
            src: 0,
            map: tensor_map_at_0(),
            coords: vec![u(0)],
            l2: None,
        }])],
    )
}

/// `ActiveMask`: each thread reads the mask of its warp's active lanes. Only an NVIDIA emitter lowers it.
fn active_mask() -> KernelFn {
    f32_kernel(
        "active_mask",
        &[ElementKind::U32],
        vec![Stmt::ActiveMask { result: 0 }],
    )
    .with_launch(block32())
}

/// `TileBind`: a tile value over four elements of a `Shared` array, one element written by thread 0.
fn tile_bind() -> KernelFn {
    let store = Stmt::Store {
        place: Place::Tile {
            tile: 0,
            index: ci(1),
        },
        value: c(1.0),
    };
    let mut k = f32_kernel(
        "tile_bind",
        &[],
        vec![
            Stmt::TileBind {
                tile: 0,
                from: crate::kernel_tile_value::TileFrom::Alloc {
                    alloc: 0,
                    origin: ci(0),
                },
            },
            on_thread0(vec![store]),
        ],
    )
    .with_launch(block32())
    .with_allocs(vec![alloc("t", MemorySpace::Shared, F32, 4)]);
    let layout = unpopped_vocab::layout_algebra::Layout::col_major(
        unpopped_vocab::layout_algebra::IntTuple::ints([4]),
    )
    .expect("four elements");
    let ty = crate::kernel_tile::TileTy::new(F32, MemorySpace::Shared, layout);
    k.tiles = vec![crate::kernel_tile::TileDecl::new("t", ty)];
    k
}

/// `TileMap`: a register fragment of four elements, filled by thread 0 with ones.
fn tile_map() -> KernelFn {
    let mut k = f32_kernel(
        "tile_map",
        &[],
        vec![on_thread0(vec![Stmt::TileMap {
            dst: 0,
            args: vec![],
            value: c(1.0),
        }])],
    )
    .with_launch(block32());
    let layout = unpopped_vocab::layout_algebra::Layout::col_major(
        unpopped_vocab::layout_algebra::IntTuple::ints([4]),
    )
    .expect("four elements");
    let ty = crate::kernel_tile::TileTy::new(F32, MemorySpace::Private, layout);
    k.tiles = vec![crate::kernel_tile::TileDecl::new("r", ty)];
    k
}

/// `PrefetchBulk`: four elements of buffer 0 brought into L2. A hint: the interpreter runs it as nothing.
fn prefetch_bulk() -> KernelFn {
    kernel(
        "prefetch_bulk",
        F32,
        Some((F32, BufferRole::Read)),
        &[],
        vec![Stmt::PrefetchBulk {
            src: buf0(),
            elems: 4,
        }],
    )
    .with_launch(block32())
}

/// `Prefetch`: the line of one element of buffer 0 brought into L2 with the evict-last priority. A hint: the interpreter
/// runs it as nothing.
fn prefetch() -> KernelFn {
    kernel(
        "prefetch",
        F32,
        Some((F32, BufferRole::Read)),
        &[],
        vec![Stmt::Prefetch {
            src: buf0(),
            level: crate::kernel::PrefetchLevel::L2EvictLast,
        }],
    )
    .with_launch(block32())
}

/// `GatherTensor`: four rows of the tensor of buffer 0, picked by the program, into `Shared`. Only an NVIDIA emitter
/// lowers it.
fn gather_tensor() -> KernelFn {
    with_tensor_map(
        "gather_tensor",
        vec![on_thread0(vec![Stmt::GatherTensor {
            dst: alloc_at(0, u(0)),
            src: 0,
            map: tensor_map_at_0(),
            col: u(0),
            rows: [u(0), u(3), u(1), u(7)],
            bar: alloc_at(1, u(0)),
        }])],
    )
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, F32, 16),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `ScatterTensor`: one tile of four rows from `Shared` into four rows of the tensor of buffer 0. Only an NVIDIA emitter
/// lowers it.
fn scatter_tensor() -> KernelFn {
    let mut k = with_tensor_map(
        "scatter_tensor",
        vec![on_thread0(vec![Stmt::ScatterTensor {
            dst: 0,
            map: tensor_map_at_0(),
            col: u(0),
            rows: [u(0), u(3), u(1), u(7)],
            src: alloc_at(0, u(0)),
        }])],
    )
    .with_allocs(vec![alloc("src", MemorySpace::Shared, F32, 16)]);
    k.params[0] = Param::buffer("dst", F32, BufferRole::Write, Some(1));
    k
}

/// `CopyTensorStore`: one 1-D tile from `Shared` into the tensor of buffer 0. Only an NVIDIA emitter lowers it.
fn copy_tensor_store() -> KernelFn {
    let mut k = with_tensor_map(
        "copy_tensor_store",
        vec![on_thread0(vec![Stmt::CopyTensorStore {
            dst: 0,
            map: tensor_map_at_0(),
            coords: vec![u(0)],
            src: alloc_at(0, u(0)),
            reduce: None,
            im2col: false,
            l2: None,
        }])],
    )
    .with_allocs(vec![alloc("src", MemorySpace::Shared, F32, 4)]);
    k.params[0] = Param::buffer("dst", F32, BufferRole::Write, Some(1));
    k
}

/// `TensorMapReplace`: change the tile size in dimension 0 of the map in buffer 1. Only an NVIDIA emitter lowers it.
fn tensor_map_replace() -> KernelFn {
    with_tensor_map(
        "tensor_map_replace",
        vec![on_thread0(vec![Stmt::TensorMapReplace {
            map: tensor_map_at_0(),
            field: TensorMapField::BoxDim {
                ord: 0,
                value: u(16),
            },
        }])],
    )
}

/// `TensorMapFence`: release this thread's changes to the tensormap proxy. Only an NVIDIA emitter lowers it.
fn tensor_map_fence() -> KernelFn {
    with_tensor_map(
        "tensor_map_fence",
        vec![on_thread0(vec![Stmt::TensorMapFence {
            scope: Scope::Device,
            acquire: None,
        }])],
    )
}

/// `TensorMapCopyFence`: a map from `Shared` into buffer 1, released. Only an NVIDIA emitter lowers it.
fn tensor_map_copy_fence() -> KernelFn {
    with_tensor_map(
        "tensor_map_copy_fence",
        vec![Stmt::TensorMapCopyFence {
            dst: tensor_map_at_0(),
            src: alloc_at(0, u(0)),
            scope: Scope::Device,
        }],
    )
    .with_allocs(vec![alloc("map", MemorySpace::Shared, U64, 16)])
}

fn tensor_map_at_0() -> Place {
    Place::Logical {
        buffer: 1,
        coords: vec![u(0)],
    }
}

/// An `F32` buffer to copy from (0) and the buffer holding its tensor map (1).
fn with_tensor_map(name: &str, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        name,
        F32,
        vec![
            Param::buffer("src", F32, BufferRole::Read, Some(1)),
            Param::buffer("map", U64, BufferRole::ReadWrite, Some(1)),
        ],
        vec![],
        Block(body),
    )
    .with_launch(block32())
}

/// `Tcgen05Alloc`: `tcgen05.alloc.cta_group::1` of 32 columns. Needs a `Tensor` allocation of 128 lanes x 32 columns.
fn tcgen05_alloc() -> KernelFn {
    f32_kernel(
        "tcgen05_alloc",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Alloc { d: 0, ncols: 32 }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![alloc("tmem", MemorySpace::Tensor, F32, 128 * 32)])
}

/// `Tcgen05Dealloc`: `tcgen05.dealloc.cta_group::1` of 32 columns. Needs a `Tensor` allocation.
fn tcgen05_dealloc() -> KernelFn {
    f32_kernel(
        "tcgen05_dealloc",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05Dealloc { d: 0, ncols: 32 }])],
    )
    .with_launch(warpgroup())
    .with_allocs(vec![alloc("tmem", MemorySpace::Tensor, F32, 128 * 32)])
}

/// `Tcgen05RelinquishPermit`: `tcgen05.relinquish_alloc_permit.cta_group::1`.
fn tcgen05_relinquish_permit() -> KernelFn {
    f32_kernel(
        "tcgen05_relinquish_permit",
        &[],
        vec![on_thread0(vec![Stmt::Tcgen05RelinquishPermit])],
    )
    .with_launch(warpgroup())
}

/// `CopyUnpack`: one group of 16 `F4E2M1` elements from a global buffer into a 16-byte `U8` `Shared` slot, completing on
/// an `mbarrier`. Needs a `Shared` byte tile and a `Shared` 64-bit element.
fn copy_unpack() -> KernelFn {
    kernel(
        "copy_unpack",
        F32,
        Some((ElementKind::F4E2M1, BufferRole::Read)),
        &[],
        vec![Stmt::CopyUnpack {
            dst: alloc_at(0, u(0)),
            src: buf0(),
            groups: 1,
            bar: alloc_at(1, u(0)),
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![
        alloc("dst", MemorySpace::Shared, U8, 16),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `AsyncCommit`: `cp.async.commit_group`.
fn async_commit() -> KernelFn {
    f32_kernel("async_commit", &[], vec![Stmt::AsyncCommit]).with_launch(block32())
}

/// `AsyncWait`: `cp.async.wait_group`.
fn async_wait() -> KernelFn {
    f32_kernel("async_wait", &[], vec![Stmt::AsyncWait { pending: 0 }]).with_launch(block32())
}

/// `CopyBulkStore`: a 16-byte bulk copy from `Shared` into a buffer.
fn copy_bulk_store() -> KernelFn {
    kernel(
        "copy_bulk_store",
        F32,
        Some((F32, BufferRole::Write)),
        &[],
        vec![Stmt::CopyBulkStore {
            dst: buf0(),
            src: alloc_at(0, u(0)),
            elems: 4,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![alloc("src", MemorySpace::Shared, F32, 4)])
}

/// `CopyBulkReduce`: [`copy_bulk_store`] adding into the buffer. Only an NVIDIA emitter lowers it.
fn copy_bulk_reduce() -> KernelFn {
    kernel(
        "copy_bulk_reduce",
        F32,
        Some((F32, BufferRole::ReadWrite)),
        &[],
        vec![Stmt::CopyBulkReduce {
            dst: buf0(),
            src: alloc_at(0, u(0)),
            elems: 4,
            op: AtomicOp::Add,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![alloc("src", MemorySpace::Shared, F32, 4)])
}

/// `CopyBulkCluster`: a 16-byte bulk copy into the other block of a two-block cluster. Only an NVIDIA emitter lowers it.
fn copy_bulk_cluster() -> KernelFn {
    f32_kernel(
        "copy_bulk_cluster",
        &[],
        vec![Stmt::CopyBulkCluster {
            dst: Place::ClusterPeer {
                alloc: 0,
                block: u(1),
                index: u(0),
            },
            src: alloc_at(0, u(0)),
            elems: 4,
            op: None,
            bar: alloc_at(1, u(0)),
        }],
    )
    .with_launch(LaunchShape::new([32, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1]))
    .with_allocs(vec![
        alloc("tile", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `StoreAsyncCluster`: a store into the other block of a two-block cluster, completing on its barrier. Only an NVIDIA
/// emitter lowers it.
fn store_async_cluster() -> KernelFn {
    f32_kernel(
        "store_async_cluster",
        &[],
        vec![Stmt::StoreAsyncCluster {
            dst: Place::ClusterPeer {
                alloc: 0,
                block: u(1),
                index: u(0),
            },
            value: ScalarExpr::Const(1.0),
            op: None,
            bar: alloc_at(1, u(0)),
        }],
    )
    .with_launch(LaunchShape::new([32, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1]))
    .with_allocs(vec![
        alloc("tile", MemorySpace::Shared, F32, 4),
        alloc("bar", MemorySpace::Shared, U64, 1),
    ])
}

/// `AsyncCopyArrive`: `cp.async.mbarrier.arrive`. Only an NVIDIA emitter lowers it.
fn async_copy_arrive() -> KernelFn {
    f32_kernel(
        "async_copy_arrive",
        &[],
        vec![Stmt::AsyncCopyArrive {
            bar: alloc_at(0, u(0)),
            noinc: false,
        }],
    )
    .with_launch(block32())
    .with_allocs(vec![alloc("bar", MemorySpace::Shared, U64, 1)])
}

/// `BulkCommit`: `cp.async.bulk.commit_group`.
fn bulk_commit() -> KernelFn {
    f32_kernel("bulk_commit", &[], vec![Stmt::BulkCommit]).with_launch(block32())
}

/// `BulkWait`: `cp.async.bulk.wait_group`.
fn bulk_wait() -> KernelFn {
    f32_kernel(
        "bulk_wait",
        &[],
        vec![Stmt::BulkWait {
            pending: 0,
            read: false,
        }],
    )
    .with_launch(block32())
}

/// `id(x) -> x`: a callee of one `F32` parameter and one result (locals 0 and 1).
fn identity_callee() -> KernelFn {
    KernelFn::new(
        "id",
        F32,
        vec![Param::scalar("x", F32, 0)],
        locals(&[F32, F32]),
        Block(vec![Stmt::Let {
            local: 1,
            init: l(0),
        }]),
    )
    .with_result(1)
}

/// `Call`: call a module function. Needs a module.
fn call() -> Fixture {
    let entry = f32_kernel(
        "call",
        &[F32],
        vec![Stmt::Call {
            callee: 1,
            args: vec![CallArg::Scalar(c(1.0))],
            result: Some(0),
        }],
    );
    Fixture::Module {
        module: Module::new(vec![entry, identity_callee()]),
        entry: 0,
    }
}

/// `CallTuple`: call a module function that returns two values. Needs a module.
fn call_tuple() -> Fixture {
    // `swap(x, y) -> (y, x)`: locals 0 and 1 the parameters, 2 and 3 the results.
    let callee = KernelFn::new(
        "swap",
        F32,
        vec![Param::scalar("x", F32, 0), Param::scalar("y", F32, 1)],
        locals(&[F32; 4]),
        Block(vec![
            Stmt::Let {
                local: 2,
                init: l(1),
            },
            Stmt::Let {
                local: 3,
                init: l(0),
            },
        ]),
    )
    .with_result(2)
    .with_results([3]);
    let entry = f32_kernel(
        "call_tuple",
        &[F32, F32],
        vec![Stmt::CallTuple {
            callee: 1,
            args: vec![CallArg::Scalar(c(1.0)), CallArg::Scalar(c(2.0))],
            results: vec![0, 1],
        }],
    );
    Fixture::Module {
        module: Module::new(vec![entry, callee]),
        entry: 0,
    }
}

/// `LaunchGrid`: start a grid of a module function. Needs a module; only a CUDA target spells it (see the note on
/// the statement).
fn launch_grid() -> Fixture {
    let child = kernel(
        "child",
        U32,
        Some((U32, BufferRole::ReadWrite)),
        &[],
        vec![Stmt::Store {
            place: buf0(),
            value: u(1),
        }],
    );
    let entry = kernel(
        "launch_grid",
        U32,
        Some((U32, BufferRole::ReadWrite)),
        &[],
        vec![Stmt::LaunchGrid {
            callee: 1,
            grid: [u(1), u(1), u(1)],
            block: [1, 1, 1],
            stream: LaunchStream::Null,
            args: vec![CallArg::Buffer(0)],
        }],
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    Fixture::Module {
        module: Module::new(vec![entry, child]),
        entry: 0,
    }
}

/// `ExternCall`: call a pure opaque declaration. Needs a module (the declaration lives in it).
fn extern_call() -> Fixture {
    let decl =
        ExternDecl::new("inc", vec![U32], vec![U32], Effects::pure()).with_body(TargetBody::new(
            "cuda-ptx",
            BodyText::Asm {
                template: "add.u32 {1}, {0}, 1;".into(),
                constraints: "=r,r".into(),
            },
        ));
    let entry = kernel(
        "extern_call",
        U32,
        Some((U32, BufferRole::ReadWrite)),
        &[U32],
        vec![Stmt::ExternCall {
            decl: 0,
            args: vec![u(1)],
            results: vec![0],
            places: vec![],
        }],
    );
    Fixture::Module {
        module: Module::new(vec![entry]).with_externs(vec![decl]),
        entry: 0,
    }
}

// ---- the public listing -----------------------------------------------------------------------------------------

/// One fixture per `Stmt` variant, as `(variant name, fixture)`, in the order of the enum.
#[must_use]
pub fn fixtures() -> Vec<(&'static str, Fixture)> {
    let k = Fixture::Kernel;
    vec![
        ("Let", k(let_())),
        ("Load", k(load())),
        ("Assign", k(assign())),
        ("Store", k(store())),
        ("LetGroup", k(let_group())),
        ("AssignGroup", k(assign_group())),
        ("StoreAggregate", k(store_aggregate())),
        ("LoadGroup", k(load_group())),
        ("MarkedLoad", k(marked_load())),
        ("MarkedMaskedLoad", k(marked_masked_load())),
        ("MarkedStore", k(marked_store())),
        ("AtomicLoad", k(atomic_load())),
        ("AtomicStore", k(atomic_store())),
        ("LoadLanes", k(load_lanes())),
        ("StoreLanes", k(store_lanes())),
        ("MaskedLoad", k(masked_load())),
        ("MaskedStore", k(masked_store())),
        ("SetPtr", k(set_ptr())),
        ("StorePtr", k(store_ptr())),
        ("PtrToInt", k(ptr_to_int())),
        ("PtrCompare", k(ptr_compare())),
        ("If", k(if_())),
        ("For", k(for_())),
        ("While", k(while_())),
        ("Break", k(break_())),
        ("Continue", k(continue_())),
        ("Return", k(return_())),
        ("Barrier", k(barrier())),
        ("AtomicRmw", k(atomic_rmw())),
        ("AtomicRmwL2", k(atomic_rmw_l2())),
        ("AtomicCas", k(atomic_cas())),
        ("AtomicCasWeak", k(atomic_cas_weak())),
        ("MulticastLoadReduce", k(multicast_load_reduce())),
        ("GridDepWait", k(grid_dep_wait())),
        ("GridDepLaunchDependents", k(grid_dep_launch_dependents())),
        ("Trap", k(trap())),
        ("Print", k(print())),
        ("Sleep", k(sleep())),
        ("ReadCounter", k(read_counter())),
        ("RegisterBudget", k(register_budget())),
        ("StreamKShare", k(stream_k_share())),
        ("WorkRequest", k(work_request())),
        ("GridRegisters", k(grid_registers())),
        ("Assume", k(assume())),
        ("LaneFact", k(lane_fact())),
        ("ScheduleHint", k(schedule_hint())),
        ("Fence", k(fence())),
        ("Collective", k(collective())),
        ("MaskedSync", k(masked_sync())),
        ("MaskedCollective", k(masked_collective())),
        ("CollectiveTuple", collective_tuple()),
        ("LaneShuffle", k(lane_shuffle())),
        ("Mma", k(mma())),
        ("MatrixLoad", k(matrix_load())),
        ("MbarInit", k(mbar_init())),
        ("MbarArrive", k(mbar_arrive())),
        ("MbarArriveDrop", k(mbar_arrive_drop())),
        ("MbarCompleteTx", k(mbar_complete_tx())),
        ("MbarWait", k(mbar_wait())),
        ("MbarExpectTx", k(mbar_expect_tx())),
        ("MbarTestWait", k(mbar_test_wait())),
        ("MbarInitFence", k(mbar_init_fence())),
        ("MbarInval", k(mbar_inval())),
        ("MbarCluster", k(mbar_cluster())),
        ("MatrixStore", k(matrix_store())),
        ("TileLoad", k(tile_load())),
        ("TileMma", k(tile_mma())),
        ("TileFill", k(tile_fill())),
        ("TileConvert", k(tile_convert())),
        ("TileAxpby", k(tile_axpby())),
        ("TileShape", k(tile_shape_op())),
        ("TileStore", k(tile_store())),
        ("BindlessLoad", k(bindless_load())),
        ("BindlessStore", k(bindless_store())),
        ("Sample", k(sample())),
        ("ImageQuery", k(image_query())),
        ("SurfaceStore", k(surface_store())),
        ("ReleaseAsyncGlobal", k(release_async_global())),
        ("MatVec", k(mat_vec())),
        ("OuterAccumulate", k(outer_accumulate())),
        ("ProxyFence", k(proxy_fence())),
        ("ClusterProxyFence", k(cluster_proxy_fence())),
        ("Wgmma", k(wgmma())),
        ("WgmmaSparse", k(wgmma_sparse())),
        ("WgmmaFence", k(wgmma_fence())),
        ("WgmmaCommit", k(wgmma_commit())),
        ("WgmmaWait", k(wgmma_wait())),
        ("Tcgen05Mma", k(tcgen05_mma())),
        ("Tcgen05MmaPair", k(tcgen05_mma_pair())),
        ("Tcgen05Cp", k(tcgen05_cp())),
        ("Tcgen05Shift", k(tcgen05_shift())),
        ("MmaRawDescriptor", k(mma_raw_descriptor())),
        ("Tcgen05Commit", k(tcgen05_commit())),
        ("Tcgen05CommitMulticast", k(tcgen05_commit_multicast())),
        ("Tcgen05Alloc", k(tcgen05_alloc())),
        ("Tcgen05Dealloc", k(tcgen05_dealloc())),
        ("Tcgen05RelinquishPermit", k(tcgen05_relinquish_permit())),
        ("Tcgen05Ld", k(tcgen05_ld())),
        ("Tcgen05St", k(tcgen05_st())),
        ("Tcgen05WaitLd", k(tcgen05_wait_ld())),
        ("Tcgen05WaitSt", k(tcgen05_wait_st())),
        ("Tcgen05Fence", k(tcgen05_fence())),
        ("CopyAsync", k(copy_async())),
        ("CopyBulk", k(copy_bulk())),
        ("CopyBulkMulticast", k(copy_bulk_multicast())),
        ("CopyUnpack", k(copy_unpack())),
        ("CopyTensor", k(copy_tensor())),
        ("CopyTensorMulticast", k(copy_tensor_multicast())),
        ("PrefetchTensor", k(prefetch_tensor())),
        ("PrefetchBulk", k(prefetch_bulk())),
        ("Prefetch", k(prefetch())),
        ("CopyTensorStore", k(copy_tensor_store())),
        ("GatherTensor", k(gather_tensor())),
        ("ScatterTensor", k(scatter_tensor())),
        ("TensorMapReplace", k(tensor_map_replace())),
        ("TensorMapFence", k(tensor_map_fence())),
        ("TensorMapCopyFence", k(tensor_map_copy_fence())),
        ("AsyncCommit", k(async_commit())),
        ("AsyncWait", k(async_wait())),
        ("CopyBulkStore", k(copy_bulk_store())),
        ("CopyBulkReduce", k(copy_bulk_reduce())),
        ("CopyBulkCluster", k(copy_bulk_cluster())),
        ("StoreAsyncCluster", k(store_async_cluster())),
        ("AsyncCopyArrive", k(async_copy_arrive())),
        ("BulkCommit", k(bulk_commit())),
        ("BulkWait", k(bulk_wait())),
        ("Call", call()),
        ("CallTuple", call_tuple()),
        ("LaunchGrid", launch_grid()),
        ("ExternCall", extern_call()),
        ("ActiveMask", k(active_mask())),
        ("TileBind", k(tile_bind())),
        ("TileMap", k(tile_map())),
    ]
}

/// The fixture for the `Stmt` variant `name`, or `None` for a name that is not a variant.
#[must_use]
pub fn fixture(name: &str) -> Option<Fixture> {
    fixtures()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, f)| f)
}

/// Kernels `check_kernel` **refuses**, each with the error it gives: a `Subgroup`-scope collective in control that may differ
/// between the lanes of one subgroup (a decline test for a *checker* rule, not an emitter's; ROADMAP U63, board 506). The oracle
/// runs a collective over every lane of its subgroup, a device over the lanes still active, so a kernel whose lanes may not all
/// arrive has no single meaning. `"CollectiveUnderDivergentIf"` puts it under `if (threadIdx.x & 1)` (`BarrierDivergent`);
/// `"CollectiveAfterDivergentReturn"` puts a `Return` under that condition before it (`CollectiveAfterReturn`). The uniform
/// control of both is the `Collective` fixture of [`fixtures`].
#[must_use]
pub fn divergent_fixtures() -> Vec<(&'static str, KernelFn, KernelError)> {
    let odd = || ScalarExpr::Binary(BinaryOp::BitAnd, Box::new(tid()), Box::new(u(1)));
    let sum = || Stmt::Collective {
        kind: CollectiveKind::Reduce(ReduceOp::Sum),
        value: l(0),
        result: 1,
        scope: Scope::Subgroup,
    };
    let set = || Stmt::Let {
        local: 0,
        init: c(1.0),
    };
    let when_odd = |then: Vec<Stmt>| Stmt::If {
        cond: odd(),
        then: Block(then),
        els: Block(vec![]),
    };
    let build =
        |name: &str, body: Vec<Stmt>| f32_kernel(name, &[F32, F32], body).with_launch(warp());
    vec![
        (
            "CollectiveUnderDivergentIf",
            build(
                "collective_under_divergent_if",
                vec![set(), when_odd(vec![sum()])],
            ),
            KernelError::BarrierDivergent,
        ),
        (
            "CollectiveAfterDivergentReturn",
            build(
                "collective_after_divergent_return",
                vec![set(), when_odd(vec![Stmt::Return]), sum()],
            ),
            KernelError::CollectiveAfterReturn,
        ),
    ]
}

// ---- the second form (ROADMAP U62) ------------------------------------------------------------------------------

/// The blocks `fixtures_simplest` tries, smallest first, each with or without a subgroup of 32: one thread, a block of 32, a block of
/// 128 (a warpgroup).
const SIMPLEST_BLOCKS: [([u32; 3], bool); 5] = [
    ([1, 1, 1], false),
    ([32, 1, 1], false),
    ([32, 1, 1], true),
    ([128, 1, 1], false),
    ([128, 1, 1], true),
];

/// `k` with the smallest launch `check_kernel` admits: one block, no cluster (unless nothing else is admitted), the devices it
/// already spans, and only the allocations it already declares. A kernel nothing in the list admits keeps its own launch.
fn simplest_launch(k: &KernelFn) -> KernelFn {
    let base = k.launch;
    let devices = base.map_or(1, |l| l.devices);
    for cluster in [None, base.and_then(|l| l.cluster)] {
        for (block, subgroup) in SIMPLEST_BLOCKS {
            let mut l =
                LaunchShape::new(block, base.map_or([1, 1, 1], |b| b.grid)).with_devices(devices);
            if cluster.is_none() {
                l.grid = [1, 1, 1];
            }
            if subgroup {
                l = l.with_subgroup(32, 32);
            }
            if let Some(dims) = cluster {
                l = l.with_cluster(dims);
            }
            let mut cand = k.clone();
            cand.launch = Some(l);
            if check_kernel(&cand).is_ok() {
                return cand;
            }
        }
    }
    k.clone()
}

/// [`fixtures`] with every kernel given its simplest launch (ROADMAP U62, baracuda's census of 20 variants whose own launch or
/// allocation stopped an emitter before the statement arm, and fishstringer's 15 with no launch at all): the smallest launch the
/// checker admits, no cluster, only the allocations the statement needs. The `Module` fixtures are returned as they are, and have no
/// `lower_kernel` entry. [`launch_needs`] names what each one needs.
#[must_use]
pub fn fixtures_simplest() -> Vec<(&'static str, Fixture)> {
    fixtures()
        .into_iter()
        .map(|(name, f)| match f {
            Fixture::Kernel(k) => (name, Fixture::Kernel(simplest_launch(&k))),
            module => (name, module),
        })
        .collect()
}

/// `k` with every `F32` (compute type, buffer elements, scalar parameters, locals, allocations) replaced by `to`, and the float
/// constants of its statements by integer ones; `None` when what comes out is not a kernel the checker admits or still names a float.
fn retyped(k: &KernelFn, to: ElementKind) -> Option<KernelFn> {
    let swap = |e: ElementKind| if e == F32 { to } else { e };
    let mut out = k.clone();
    out.compute = swap(out.compute);
    for p in &mut out.params {
        match &mut p.kind {
            ParamKind::Buffer { elem, .. } => *elem = swap(*elem),
            ParamKind::Scalar { ty, .. } => *ty = swap(*ty),
            _ => {}
        }
    }
    for d in &mut out.locals {
        d.elem = swap(d.elem);
    }
    for a in &mut out.allocs {
        a.elem = swap(a.elem);
    }
    retype_block(&mut out.body, to);
    let text = format!("{out:?}");
    let floats = ["F32", "F16", "Bf16", "Const("];
    (!floats.iter().any(|f| text.contains(f)) && check_kernel(&out).is_ok()).then_some(out)
}

/// The float constants in the value positions of `b` (recursing into the bodies of `If`, `For` and `While`), as integers of `to`.
fn retype_block(b: &mut Block, to: ElementKind) {
    let int = |e: &mut ScalarExpr| {
        if let ScalarExpr::Const(v) = e {
            *e = ScalarExpr::ConstInt(*v as i128, to);
        }
    };
    for st in &mut b.0 {
        match st {
            Stmt::Let { init: e, .. }
            | Stmt::Assign { value: e, .. }
            | Stmt::Store { value: e, .. }
            | Stmt::MarkedStore { value: e, .. }
            | Stmt::AtomicStore { value: e, .. }
            | Stmt::StoreAsyncCluster { value: e, .. }
            | Stmt::MaskedStore { value: e, .. }
            | Stmt::MaskedLoad { fill: e, .. }
            | Stmt::MarkedMaskedLoad { fill: e, .. }
            | Stmt::AtomicRmw { value: e, .. }
            | Stmt::AtomicRmwL2 { value: e, .. }
            | Stmt::TileFill { value: e, .. } => int(e),
            Stmt::If { then, els, .. } => {
                retype_block(then, to);
                retype_block(els, to);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => retype_block(body, to),
            _ => {}
        }
    }
}

/// The fixtures that have an **integer-typed** form (`I32` compute, buffer and locals, integer constants), each at its simplest
/// launch (ROADMAP U62, vulkane: glsl, wgsl and hlsl refuse every `F32` fixture on its dtype before any statement arm). A fixture
/// that is float by nature (`Mma`, `MatrixLoad`, `Wgmma`, `TileMma` ...) has none and is not listed.
#[must_use]
pub fn fixtures_integer() -> Vec<(&'static str, Fixture)> {
    fixtures_simplest()
        .into_iter()
        .filter_map(|(name, f)| match f {
            Fixture::Kernel(k) => retyped(&k, I32).map(|r| (name, Fixture::Kernel(r))),
            Fixture::Module { .. } => None,
        })
        .collect()
}

/// The fixtures whose `Shared` 64-bit `mbarrier` (or a copy's barrier) wants a **`U64` compute type** (ROADMAP U62, vulkane: spirv
/// stops them at "not a static shared array of the compute dtype"): `MbarInit`, `MbarArrive`, `MbarArriveDrop`, `MbarCompleteTx`, `MbarWait`,
/// `MbarExpectTx`, `MbarTestWait`, `MbarInitFence`, `MbarInval`, `MbarCluster`, `CopyBulk`, `CopyBulkMulticast`, `CopyUnpack`, `Tcgen05Commit` and `Tcgen05CommitMulticast`, with a `U64` compute type, at their simplest launch.
#[must_use]
pub fn fixtures_u64_compute() -> Vec<(&'static str, Fixture)> {
    const NAMES: [&str; 15] = [
        "MbarInit",
        "MbarArrive",
        "MbarArriveDrop",
        "MbarCompleteTx",
        "MbarWait",
        "MbarExpectTx",
        "MbarTestWait",
        "MbarInitFence",
        "MbarInval",
        "MbarCluster",
        "CopyBulk",
        "CopyBulkMulticast",
        "CopyUnpack",
        "Tcgen05Commit",
        "Tcgen05CommitMulticast",
    ];
    fixtures_simplest()
        .into_iter()
        .filter(|(name, _)| NAMES.contains(name))
        .filter_map(|(name, f)| match f {
            Fixture::Kernel(k) => retyped(&k, U64).map(|r| (name, Fixture::Kernel(r))),
            Fixture::Module { .. } => None,
        })
        .collect()
}

/// The launch and allocation features the simplest fixture for `name` needs, computed from the fixture (so it cannot drift from it):
/// `"block 128x1x1, grid 1x1x1, subgroup 32; allocations: bar (Shared U64 Static(1))"`, or for a `Module` fixture a line that says
/// it has no `lower_kernel` entry. `None` for a name that is not a variant.
#[must_use]
pub fn launch_needs(name: &str) -> Option<String> {
    let (_, f) = fixtures_simplest().into_iter().find(|(n, _)| *n == name)?;
    let Fixture::Kernel(k) = f else {
        return Some("a module (checked with check_module): it has no lower_kernel entry".into());
    };
    let join = |d: [u32; 3]| format!("{}x{}x{}", d[0], d[1], d[2]);
    let launch = k.launch.map_or_else(
        || "no launch".to_string(),
        |l| {
            let sub = l
                .subgroup
                .map_or(String::new(), |s| format!(", subgroup {s:?}"));
            let dev = if l.devices > 1 {
                format!(", {} devices", l.devices)
            } else {
                String::new()
            };
            format!("block {}, grid {}{sub}{dev}", join(l.block), join(l.grid))
        },
    );
    let allocs: Vec<String> = k
        .allocs
        .iter()
        .map(|a| format!("{} ({:?} {:?} {:?})", a.name, a.space, a.elem, a.extent))
        .collect();
    let allocs = if allocs.is_empty() {
        "none".to_string()
    } else {
        allocs.join(", ")
    };
    Some(format!("{launch}; allocations: {allocs}"))
}

/// What the fixture for `name` needs that is unusual, in a few words, or `""` for a plain single-thread kernel:
/// `"module"` (a `check_module` fixture), `"launch"`, `"warp launch"`, `"warpgroup launch"`, `"multi-device launch"`,
/// `"tensor memory"`, `"operand layouts"` (a tile layout, here the oracle-only row-major one), `"mbarrier"`
/// (a `Shared` 64-bit element), `"shared tile"`. Several are joined with a comma.
#[must_use]
pub fn needs(name: &str) -> &'static str {
    match name {
        "Barrier"
        | "AtomicRmw"
        | "AtomicCas"
        | "AtomicCasWeak"
        | "GridDepWait"
        | "GridDepLaunchDependents"
        | "Fence"
        | "ProxyFence"
        | "AsyncCommit"
        | "AsyncWait"
        | "BulkCommit"
        | "BulkWait" => "launch",
        "MulticastLoadReduce" => "multi-device launch",
        "Collective" => "warp launch",
        "MaskedSync" | "MaskedCollective" => "warp launch",
        "Mma" => "warp launch, register fragments",
        "MatrixLoad" | "MatrixStore" => "warp launch, shared tile",
        "TileLoad" | "TileMma" | "TileFill" | "TileConvert" | "TileShape" | "TileStore"
        | "TileAxpby" => "launch, tile allocations",
        "MbarInit" | "MbarArrive" | "MbarArriveDrop" | "MbarCompleteTx" | "MbarWait"
        | "MbarExpectTx" | "MbarTestWait" | "MbarInitFence" | "MbarInval" | "AsyncCopyArrive" => {
            "launch, mbarrier"
        }
        "CopyAsync" | "CopyBulkStore" | "CopyBulkReduce" => "launch, shared tile",
        "CopyBulkCluster" | "StoreAsyncCluster" => {
            "launch, two-block cluster, shared tile, mbarrier"
        }
        "CopyBulk" | "CopyUnpack" => "launch, shared tile, mbarrier",
        "CopyBulkMulticast" => "launch, two-block cluster, shared tile, mbarrier",
        "MbarCluster" => "launch, two-block cluster, mbarrier",
        "ClusterProxyFence" => "launch, two-block cluster",
        "CopyTensor" => "launch, shared tile, mbarrier, tensor map",
        "CopyTensorMulticast" => "launch, two-block cluster, shared tile, mbarrier, tensor map",
        "PrefetchTensor" => "launch, tensor map",
        "PrefetchBulk" | "Prefetch" | "ActiveMask" | "TileBind" | "TileMap" => "launch",
        "CopyTensorStore" | "ScatterTensor" => "launch, shared tile, tensor map",
        "GatherTensor" => "launch, shared tile, mbarrier, tensor map",
        "TensorMapReplace" | "TensorMapFence" => "launch, tensor map",
        "TensorMapCopyFence" => "launch, shared array, tensor map",
        "Wgmma" | "WgmmaSparse" => "warpgroup launch, shared tiles, operand layouts",
        "WgmmaFence" | "WgmmaCommit" | "WgmmaWait" => "warpgroup launch",
        "Tcgen05Mma" => "warpgroup launch, shared tiles, tensor memory, operand layouts",
        "Tcgen05MmaPair" => "warpgroup launch, two-block cluster, shared tiles, tensor memory",
        "Tcgen05Cp" => "warpgroup launch, shared source, tensor memory, operand layouts",
        "Tcgen05Shift" => "warpgroup launch, tensor memory",
        "MmaRawDescriptor" => "warpgroup launch, shared operands, tensor memory",
        "Tcgen05Commit" => "warpgroup launch, mbarrier",
        "Tcgen05CommitMulticast" => "warpgroup launch, two-block cluster, mbarrier",
        "Tcgen05Ld" | "Tcgen05St" => "warpgroup launch, tensor memory",
        "Tcgen05Alloc" | "Tcgen05Dealloc" => "warpgroup launch, tensor memory",
        "Tcgen05RelinquishPermit" | "Tcgen05WaitLd" | "Tcgen05WaitSt" | "Tcgen05Fence" => {
            "warpgroup launch"
        }
        "CollectiveTuple" | "Call" | "CallTuple" | "LaunchGrid" | "ExternCall" => "module",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::BarrierKind;

    /// Every statement of `body`, recursing into `If`, `For` and `While`.
    fn walk<'a>(body: &'a [Stmt], out: &mut Vec<&'a Stmt>) {
        for st in body {
            out.push(st);
            match st {
                Stmt::If { then, els, .. } => {
                    walk(&then.0, out);
                    walk(&els.0, out);
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => walk(&body.0, out),
                _ => {}
            }
        }
    }

    #[test]
    fn every_variant_has_exactly_one_fixture_and_no_fixture_is_extra() {
        let all = fixtures();
        for name in ALL {
            let n = all.iter().filter(|(f, _)| f == name).count();
            assert_eq!(n, 1, "variant {name} has {n} fixtures, want exactly 1");
        }
        for (name, _) in &all {
            assert!(ALL.contains(name), "fixture {name} is not a Stmt variant");
        }
        assert_eq!(all.len(), ALL.len());
        // the order is the enum's
        let names: Vec<&str> = all.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ALL);
        // the positive control: the enum has 96 variants on this base; U92 adds two, U98 and U99 one each,
        // `PtrCompare` one, U103 two more, U108 one, U52's whole-aggregate load one, U104 two, `TileShape` one and
        // `ClusterProxyFence` and `Tcgen05St` one each, `TileAxpby` one, `LaneShuffle` one, `Tcgen05Fence` and `MbarArriveDrop` one each, `PrefetchBulk` one, `Prefetch` one (U101), `ImageQuery` one, `WgmmaSparse` one, `LoadLanes` and `StoreLanes`, `ActiveMask` one, `TileBind` one, `TileMap` one
        assert_eq!(
            ALL.len(),
            133,
            "the Stmt variants this list was written for"
        );
    }

    #[test]
    fn every_divergent_fixture_is_refused_with_its_error_and_its_uniform_control_is_admitted() {
        let divergent = divergent_fixtures();
        assert_eq!(divergent.len(), 2);
        for (name, k, err) in divergent {
            assert_eq!(crate::kernel::check_kernel(&k), Err(err), "{name}");
        }
        // the control: the uniform form of the same collective passes
        let Some(Fixture::Kernel(k)) = fixture("Collective") else {
            panic!("the Collective fixture is a kernel");
        };
        assert_eq!(crate::kernel::check_kernel(&k), Ok(()));
    }

    #[test]
    fn fixture_names_are_unique() {
        let mut names: Vec<&str> = fixtures().iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "a fixture name is listed twice");
        let mut all = ALL.to_vec();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), ALL.len(), "a variant is listed twice in ALL");
    }

    #[test]
    fn every_fixture_passes_its_checker() {
        let mut failed = Vec::new();
        for (name, f) in fixtures() {
            if let Err(e) = f.check() {
                eprintln!("FIXTURE {name} FAILS: {e:?}");
                failed.push(name);
            }
        }
        assert!(
            failed.is_empty(),
            "fixtures the checker refuses: {failed:?}"
        );
    }

    #[test]
    fn every_fixture_really_contains_its_variant() {
        for (name, f) in fixtures() {
            let mut stmts = Vec::new();
            for func in f.functions() {
                walk(&func.body.0, &mut stmts);
            }
            assert!(
                stmts.iter().any(|st| variant_name(st) == name),
                "the fixture for {name} contains no {name} statement (it has {:?})",
                stmts.iter().map(|s| variant_name(s)).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn lookup_and_needs_agree_with_the_list() {
        for (name, f) in fixtures() {
            assert_eq!(fixture(name), Some(f.clone()), "{name}");
            let module = matches!(f, Fixture::Module { .. });
            assert_eq!(
                needs(name).contains("module"),
                module,
                "{name}: needs() and the fixture disagree on a module"
            );
        }
        assert_eq!(fixture("NotAVariant"), None);
    }

    fn kernel_of(f: &Fixture) -> &KernelFn {
        let Fixture::Kernel(k) = f else {
            panic!("a kernel fixture")
        };
        k
    }

    fn has_own_variant(name: &str, f: &Fixture) -> bool {
        let mut stmts = Vec::new();
        for func in f.functions() {
            walk(&func.body.0, &mut stmts);
        }
        stmts.iter().any(|st| variant_name(st) == name)
    }

    #[test]
    fn the_simplest_form_is_valid_ordered_and_really_the_smallest_launch() {
        let all = fixtures_simplest();
        let names: Vec<&str> = all.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ALL, "the same variants in the same order");
        for (name, f) in &all {
            assert_eq!(f.check(), Ok(()), "{name}");
            let Fixture::Kernel(k) = f else { continue };
            let l = k.launch.expect("every kernel fixture has a launch");
            // the launch is the first of the list the checker admits: every smaller candidate is refused (a control that the search
            // is a search and not a constant)
            let at = SIMPLEST_BLOCKS
                .iter()
                .position(|&(b, sub)| b == l.block && sub == l.subgroup.is_some())
                .unwrap_or_else(|| panic!("{name}: launch {l:?} is not in the list"));
            for &(block, sub) in &SIMPLEST_BLOCKS[..at] {
                let mut smaller = LaunchShape::new(block, [1, 1, 1]).with_devices(l.devices);
                if sub {
                    smaller = smaller.with_subgroup(32, 32);
                }
                let mut cand = k.clone();
                cand.launch = Some(smaller);
                assert!(
                    check_kernel(&cand).is_err(),
                    "{name}: {block:?} is admitted"
                );
            }
        }
        let launch = |n: &str| {
            let Some((_, f)) = all.iter().find(|(m, _)| *m == n) else {
                panic!("{n}")
            };
            kernel_of(f).launch.expect("a launch")
        };
        assert_eq!(
            launch("Let").block,
            [1, 1, 1],
            "a plain kernel needs one thread"
        );
        assert_eq!(launch("Mma").block, [32, 1, 1], "a warp");
        assert!(launch("Mma").subgroup.is_some());
        assert_eq!(launch("Wgmma").block, [128, 1, 1], "a warpgroup");
        assert_eq!(
            launch("MulticastLoadReduce").devices,
            2,
            "the devices it needs are kept"
        );
    }

    #[test]
    fn the_integer_form_is_integer_typed_valid_and_has_its_variant() {
        let all = fixtures_integer();
        let names: Vec<&str> = all.iter().map(|(n, _)| *n).collect();
        for want in [
            "Let",
            "Load",
            "Assign",
            "Store",
            "MaskedLoad",
            "MaskedStore",
            "If",
            "For",
            "While",
            "Break",
            "Continue",
            "Return",
            "AtomicRmw",
            "TileLoad",
            "TileFill",
            "TileStore",
        ] {
            assert!(names.contains(&want), "{want} has an integer form");
        }
        for float_by_nature in [
            "Mma",
            "MatrixLoad",
            "Wgmma",
            "TileMma",
            "Tcgen05Mma",
            "Tcgen05MmaPair",
        ] {
            assert!(
                !names.contains(&float_by_nature),
                "{float_by_nature} has none"
            );
        }
        for (name, f) in &all {
            assert_eq!(f.check(), Ok(()), "{name}");
            let k = kernel_of(f);
            assert_eq!(k.compute, I32, "{name}");
            let text = format!("{k:?}");
            assert!(
                !text.contains("F32") && !text.contains("Const("),
                "{name} names a float"
            );
            assert!(has_own_variant(name, f), "{name}");
        }
    }

    #[test]
    fn the_u64_compute_form_is_the_mbarrier_and_copy_fixtures() {
        let all = fixtures_u64_compute();
        let mut names: Vec<&str> = all.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        let mut want = [
            "MbarInit",
            "MbarArrive",
            "MbarArriveDrop",
            "MbarCompleteTx",
            "MbarWait",
            "MbarExpectTx",
            "MbarTestWait",
            "MbarInitFence",
            "MbarInval",
            "MbarCluster",
            "CopyBulk",
            "CopyBulkMulticast",
            "CopyUnpack",
            "Tcgen05Commit",
            "Tcgen05CommitMulticast",
        ];
        want.sort_unstable();
        assert_eq!(names, want);
        for (name, f) in &all {
            assert_eq!(f.check(), Ok(()), "{name}");
            assert_eq!(kernel_of(f).compute, U64, "{name}");
            assert!(has_own_variant(name, f), "{name}");
        }
    }

    #[test]
    fn launch_needs_names_the_launch_and_allocations_of_every_fixture() {
        for name in ALL {
            let line = launch_needs(name).unwrap_or_else(|| panic!("{name}"));
            assert!(!line.is_empty(), "{name}");
            assert_eq!(
                line.contains("no lower_kernel entry"),
                needs(name).contains("module"),
                "{name}"
            );
        }
        assert_eq!(launch_needs("NotAVariant"), None);
        let wgmma = launch_needs("Wgmma").expect("listed");
        assert!(
            wgmma.contains("block 128x1x1") && wgmma.contains("Shared Bf16"),
            "{wgmma}"
        );
        assert!(
            launch_needs("MbarInit")
                .expect("listed")
                .contains("Shared U64")
        );
        assert!(
            launch_needs("MulticastLoadReduce")
                .expect("listed")
                .contains("2 devices")
        );
    }

    #[test]
    fn barrier_kind_is_full_in_the_barrier_fixture() {
        // the one place a fixture pins a field the checker could vary
        let Some(Fixture::Kernel(k)) = fixture("Barrier") else {
            panic!("a kernel fixture")
        };
        assert!(matches!(
            k.body.0[0],
            Stmt::Barrier {
                kind: BarrierKind::Full,
                ..
            }
        ));
    }
}
