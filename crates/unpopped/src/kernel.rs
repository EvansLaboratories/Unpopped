// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The kernel layer, v0** (`docs/ir-kernel-layer.md`): the program of one logical thread, as
//! typed statements over locals and buffer elements.
//!
//! A separate artifact from [`crate::ir::OpDef`] (PM ruling 2026-10-28): nothing here is a field
//! of `OpDef` or `KernelPlan`, no `Backend` or `Frontend` trait mentions it, and the plan gate has
//! nothing to decline because nothing in v0 reaches a plan. The only change to the intent layer is
//! the [`ScalarExpr::Local`] leaf.
//!
//! [`check_kernel`] is the scope and type checker. Its error for each rule is pinned by a
//! known-bad mutation in `tests/kernel_layer.rs`, each paired with the unmutated program passing.
//!
//! U3 row 4 adds execution ids ([`ScalarExpr::Exec`]), a launch shape, memory-space allocations
//! ([`Place::Alloc`]) and [`Stmt::Barrier`] (`docs/u3-row4-scopes-and-memory-spaces.md`); the checker
//! knows them, and `oracle::kernel_launch::run_launch` runs them (`run_kernel` runs unlaunched
//! kernels only).
//!
//! Pointer values ([`Stmt::SetPtr`], [`Place::Ptr`], pointer arrays and pointer and integer conversion) are in
//! `docs/design-u9c-place-ptr.md`; the effect set of a kernel is computed by [`crate::effects`]. `Stmt::Call` and the module type landed later (`check_module`, `run_module`).

use serde::{Deserialize, Serialize};
use unpopped_vocab::ElementKind;

pub use crate::kernel_check::check_kernel;
pub use crate::kernel_module::check_module;

use crate::exec::{AllocDecl, LaunchShape, MemorySpace, Scope};
use crate::ir::{ReduceOp, ScalarExpr};
use crate::mma::MmaAtom;
use crate::schedule::{ScheduleError, ScheduleSpec};
use crate::types::{Ty, TypeError};

/// What a buffer parameter may do. Checked by [`check_kernel`] against every `Load` and `Store`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferRole {
    /// Loaded from only. For an **entry** function (one nothing in its module calls) the launcher guarantees the buffer is
    /// distinct storage from every other parameter of the launch (the oracle passes distinct buffers; an emitted kernel states it
    /// as `BufferGuarantee::restrict`), so no thread of the launch writes it: the barrier-uniformity check treats a load from it
    /// at a uniform index as uniform. A function reached through a `Call` gets no such guarantee (`CallArg::Buffer` aliases).
    Read,
    /// Stored to only.
    Write,
    /// Loaded from and stored to.
    ReadWrite,
}

impl BufferRole {
    pub(crate) const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    pub(crate) const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// What a parameter is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ParamKind {
    /// A buffer of `elem` elements addressed by logical coordinates.
    Buffer {
        /// Element type.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
        /// Which accesses are legal.
        role: BufferRole,
        /// The number of coordinates a `Place::Logical` must carry, when known.
        rank: Option<u8>,
    },
    /// A scalar argument, readable as the local `local` (in scope everywhere, never assigned).
    Scalar {
        /// Type of the argument.
        #[serde(with = "crate::text::ek")]
        ty: ElementKind,
        /// The local id it is bound to.
        local: u32,
    },
    /// An array of `len` pointers the host fills before launch (ROADMAP U107, `docs/design-u9c-place-ptr.md` section 12). Each
    /// element names a bound buffer parameter of element type `elem` and an element offset into it. The kernel only reads
    /// the array, through [`PtrExpr::FromArray`]; `role` says what the **pointees** allow.
    PtrArray {
        /// Element type of every pointee.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
        /// Which accesses through the pointers are legal.
        role: BufferRole,
        /// The number of pointers.
        len: u32,
    },
    /// A pointer argument of a called function (`docs/design-pointer-group.md` piece 2a): the caller's pointer local, passed
    /// by value. It is readable as the pointer local `local` (declared with `LocalDecl::pointer(elem, space)`, in scope
    /// everywhere, never set). `space` is a written one: a call checks that the argument's local names the same space, never
    /// that a space is found out; only `Global` and `Constant` are stated (never `Generic`), and no emitter chooses where an argument
    /// is placed from it. `role` says what the pointer may be used for in the callee, and every base the caller's
    /// argument may name must allow it. A launched entry function has none (the host supplies no pointer).
    Pointer {
        /// Element type of the pointee.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
        /// The space the pointer is declared in (never `Generic`).
        space: MemorySpace,
        /// What the callee may do through it.
        role: BufferRole,
        /// The pointer local it is bound to.
        local: u32,
    },
    /// A group of scalar arguments passed together (ROADMAP U23): each field is readable as its own local, exactly as a
    /// [`ParamKind::Scalar`] is. The group describes a layout (offsets, size, alignment) and carries no thread-set, memory-kind
    /// or copy-count annotation and chooses no storage: that no-annotation rule is the U23 guard
    /// (its test module is still named `kernel_interface::layout_only_guard`, a historical name).
    /// An emitter may pass it by value or by address, or flatten it; `KernelInterface::params_block` records the layout.
    Struct {
        /// The fields, in declaration order.
        fields: Vec<StructField>,
    },
}

/// One scalar field of a [`ParamKind::Struct`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StructField {
    /// Name, for diagnostics.
    pub name: String,
    /// Type of the field.
    #[serde(with = "crate::text::ek")]
    pub ty: ElementKind,
    /// The local id it is bound to (in scope everywhere, never assigned).
    pub local: u32,
    /// `Some((space, role))` when the field is a **pointer** to `ty` in the stated `space` (`Global` or `Constant`, never
    /// `Generic`), used in the callee as `role`: the field is then a pointer local, as a [`ParamKind::Pointer`]'s is. Only a
    /// function something calls may have one (the host supplies no pointer), and only a [`CallArg::Group`] fills it. Nothing
    /// is rewritten by it and no emitter picks a placement from the space.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<(MemorySpace, BufferRole)>,
}

impl StructField {
    /// A field `name` of type `ty` bound to local `local`.
    #[must_use]
    pub fn new(name: impl Into<String>, ty: ElementKind, local: u32) -> Self {
        Self {
            name: name.into(),
            ty,
            local,
            pointer: None,
        }
    }

    /// A pointer field `name` to `ty` in `space`, used as `role`, bound to the pointer local `local`.
    #[must_use]
    pub fn pointer(
        name: impl Into<String>,
        ty: ElementKind,
        (space, role): (MemorySpace, BufferRole),
        local: u32,
    ) -> Self {
        Self {
            name: name.into(),
            ty,
            local,
            pointer: Some((space, role)),
        }
    }
}

/// One kernel parameter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Param {
    /// Name, for diagnostics.
    pub name: String,
    /// What it is.
    pub kind: ParamKind,
}

impl Param {
    /// A pointer-array parameter of `len` pointers to buffers of `elem`, whose accesses `role` allows (ROADMAP U107).
    #[must_use]
    pub fn ptr_array(
        name: impl Into<String>,
        elem: ElementKind,
        role: BufferRole,
        len: u32,
    ) -> Self {
        Self {
            name: name.into(),
            kind: ParamKind::PtrArray { elem, role, len },
        }
    }

    /// A pointer parameter of a called function: a pointer to `elem` in the written `space`, bound to the pointer local `local`,
    /// that the callee uses as `role` allows (`docs/design-pointer-group.md` piece 2a).
    #[must_use]
    pub fn pointer(
        name: impl Into<String>,
        (elem, space): (ElementKind, MemorySpace),
        role: BufferRole,
        local: u32,
    ) -> Self {
        Self {
            name: name.into(),
            kind: ParamKind::Pointer {
                elem,
                space,
                role,
                local,
            },
        }
    }

    /// A buffer parameter.
    #[must_use]
    pub fn buffer(
        name: impl Into<String>,
        elem: ElementKind,
        role: BufferRole,
        rank: Option<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            kind: ParamKind::Buffer { elem, role, rank },
        }
    }

    /// A struct parameter: scalar `fields`, each bound to its own local (ROADMAP U23).
    #[must_use]
    pub fn structure(name: impl Into<String>, fields: Vec<StructField>) -> Self {
        Self {
            name: name.into(),
            kind: ParamKind::Struct { fields },
        }
    }

    /// A scalar parameter bound to local `local`.
    #[must_use]
    pub fn scalar(name: impl Into<String>, ty: ElementKind, local: u32) -> Self {
        Self {
            name: name.into(),
            kind: ParamKind::Scalar { ty, local },
        }
    }
}

/// The declared type of a local: `lanes == 1` is a scalar, `2` or `4` a packed value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LocalDecl {
    /// Element type.
    #[serde(with = "crate::text::ek")]
    pub elem: ElementKind,
    /// Lane count: `1` (scalar), `2` or `4`.
    pub lanes: u8,
    /// `Some(space)`: a pointer to `elem` values in `space` (ROADMAP U9c). Only [`Stmt::SetPtr`] sets such a local and only
    /// [`Place::Ptr`] reads through it; it is never a value in an expression.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<MemorySpace>,
    /// `Some(len)`: a per-thread array of `len` such pointers (ROADMAP U104; `pointer` is then `Some`). Its elements are
    /// written by [`Stmt::StorePtr`] and read by [`PtrExpr::Element`]; it is in scope in the whole function.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array: Option<u32>,
}

impl LocalDecl {
    /// A scalar local.
    #[must_use]
    pub const fn scalar(elem: ElementKind) -> Self {
        Self {
            elem,
            lanes: 1,
            pointer: None,
            array: None,
        }
    }

    /// A packed local of `lanes` lanes.
    #[must_use]
    pub const fn packed(elem: ElementKind, lanes: u8) -> Self {
        Self {
            elem,
            lanes,
            pointer: None,
            array: None,
        }
    }

    /// A pointer local: points at `elem` values in `space`.
    #[must_use]
    pub const fn pointer(elem: ElementKind, space: MemorySpace) -> Self {
        Self {
            elem,
            lanes: 1,
            pointer: Some(space),
            array: None,
        }
    }

    /// A per-thread array of `len` pointers to `elem` values in `space`.
    #[must_use]
    pub const fn pointer_array(elem: ElementKind, space: MemorySpace, len: u32) -> Self {
        Self {
            elem,
            lanes: 1,
            pointer: Some(space),
            array: Some(len),
        }
    }

    /// The [`Ty`] this declaration denotes.
    #[must_use]
    pub const fn ty(self) -> Ty {
        if self.lanes == 1 {
            Ty::Scalar(self.elem)
        } else {
            Ty::Packed(self.elem, self.lanes)
        }
    }
}

/// What a pointer is made from (ROADMAP U9c).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PtrBase {
    /// Buffer parameter by index (space `Global`).
    Buffer(u32),
    /// Allocation by index.
    Alloc(u32),
    /// The `Shared` allocation `alloc` of the block of the cluster with rank `rank` (space [`MemorySpace::ClusterShared`]). Only the
    /// interpreter holds one, made by [`PtrExpr::Peer`]; a program names none, and the checker sees the allocation alone.
    Peer {
        /// Index into [`KernelFn::allocs`]; a `Shared` allocation.
        alloc: u32,
        /// The block's rank in the cluster, `x` fastest.
        rank: u32,
    },
}

/// The comparison a [`Stmt::PtrCompare`] makes between two pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PtrCompareOp {
    /// Whether the two pointers name the same element. Two pointers into different memories are never equal.
    Eq,
    /// Whether the first pointer names an earlier element than the second. Defined only when both point into the same
    /// memory: the interpreter traps on two different memories.
    Lt,
}

/// The right-hand side of a [`Stmt::SetPtr`]. Offsets count elements. There is no null. The one way a program observes
/// how a pointer is represented is [`Stmt::PtrToInt`], whose integer is meaningful only in the launch that made it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PtrExpr {
    /// The address of element `index` of `base`.
    Base {
        /// The buffer or allocation.
        base: PtrBase,
        /// An integer expression.
        index: ScalarExpr,
    },
    /// `from` plus `by` elements.
    Offset {
        /// A set pointer local.
        from: u32,
        /// An integer expression.
        by: ScalarExpr,
    },
    /// The pointer the host stored at `index` of the [`ParamKind::PtrArray`] parameter `array`.
    FromArray {
        /// Parameter index of a pointer array.
        array: u32,
        /// An integer expression.
        index: ScalarExpr,
    },
    /// `then` where `cond != 0`, else `els`.
    Select {
        /// Any scalar type, tested `!= 0`.
        cond: ScalarExpr,
        /// A set pointer local.
        then: u32,
        /// A set pointer local.
        els: u32,
    },
    /// The same element and offset as the `Shared` pointer `from`, **in the block of this cluster with rank `rank`** (`x` fastest, as
    /// [`Place::ClusterPeer`]'s `block`); the destination local is declared in [`MemorySpace::ClusterShared`]. The launch must name
    /// cluster dimensions. The rank is a run-time value the checker does not track and the interpreter keeps beside the base and
    /// offset; no integer address of the result exists, and no pass or emitter derives one from the rank (ROADMAP U19, piece 5a).
    Peer {
        /// A set pointer local into a `Shared` allocation.
        from: u32,
        /// An integer expression: the rank of the block that owns the memory.
        rank: ScalarExpr,
    },
    /// The pointer stored at `index` of the pointer array `array` (ROADMAP U104).
    Element {
        /// A local declared with [`LocalDecl::pointer_array`].
        array: u32,
        /// An integer expression.
        index: ScalarExpr,
    },
    /// The pointer a [`Stmt::PtrToInt`] integer (plus or minus a whole number of elements, in bytes) names, in the space
    /// the destination local declares (ROADMAP U104). An integer from anywhere else names nothing.
    FromInt {
        /// An integer expression.
        value: ScalarExpr,
    },
    /// A typed view of a byte region: the address `byte_offset` **bytes** into `base`, read and written as the destination local's
    /// pointee `T` (the `(T*)(bytes + n)` of C). `base` is a `Shared` or `Private` allocation, or a buffer parameter, whose
    /// element is `U8` or `I8`; `T` is a scalar of a whole number of bytes. The offset is never rounded, masked or aligned: it must
    /// be a whole multiple of `T`'s size, and one that is not traps when the pointer is set (naming the line that made the view).
    /// Later [`PtrExpr::Offset`]s count `T` elements. A view and its base name the same bytes (no aliasing rule); an access past the
    /// end is the usual typed out-of-range trap, and an element read before its bytes were all written is the uninitialised-read
    /// trap. The result keeps the base's memory space. No emitter lowers it yet: each declines by name.
    ByteView {
        /// The byte allocation or buffer.
        base: PtrBase,
        /// An integer expression: bytes from the start of `base`.
        byte_offset: ScalarExpr,
    },
}

/// A storage location. `Logical` is named by **logical** coordinates: the element the operand's
/// view (strides, broadcast, reversal) selects, as the oracle's writeback does; it keeps meaning
/// "through the view". `Alloc` is an element of a declared array in a memory space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Place {
    /// The element of buffer parameter `buffer` at `coords`.
    Logical {
        /// Index into [`KernelFn::params`].
        buffer: u32,
        /// One integer expression per axis.
        coords: Vec<ScalarExpr>,
    },
    /// The element at flat `index` of the allocation `alloc` (decision D-R4-3: arrays by id, no
    /// pointer values).
    Alloc {
        /// Index into [`KernelFn::allocs`].
        alloc: u32,
        /// An integer expression: the flat element index.
        index: ScalarExpr,
    },
    /// The `elem`-typed value at **byte** `byte_offset` of the storage of buffer parameter `buffer` (ROADMAP U9c, level (b);
    /// `docs/options-u9c-pointer-values.md`): the `(elem*)((char*)buffer + byte_offset)` of C and the byte-addressed `ld`/`st` of
    /// PTX. There is no pointer value, only a base named by a parameter and an integer offset. Byte 0 is the buffer's first
    /// element (its view origin); strides and shape are **ignored** (raw is bytes of the storage, not "through the view").
    /// `elem` need not be the buffer's element type (a width-punned access). Traps, never UB: a `byte_offset` that is not a
    /// multiple of `elem`'s size (misaligned), or an access outside the buffer's bytes. `elem` is a scalar of a whole number
    /// of bytes (no sub-byte or untyped kind). The race detector sees the access at the granularity of the buffer's own
    /// elements: every element the bytes touch is logged, so two threads writing different bytes of one wider element are
    /// reported as a race the hardware would not have (conservative). Taken by `Load`, `Store`, `MaskedLoad` and `MaskedStore`,
    /// by `AtomicRmw` and `AtomicCas` (one indivisible step at the byte offset, logged as an atomic, so concurrent atomics on
    /// the same bytes do not race), and as the source of a `CopyAsync`. A `Load` into or a `Store` of a packed value here is
    /// one vector access (ROADMAP U15): the byte position is a multiple of the whole vector's size.
    Raw {
        /// Index into [`KernelFn::params`]; a buffer.
        buffer: u32,
        /// An integer expression: the byte offset from the buffer's first element.
        byte_offset: ScalarExpr,
        /// The type of the value accessed.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
    },
    /// The `elem`-typed value at **byte** `byte_offset` of the allocation `alloc` (a `Shared` or `Private` one; ROADMAP U9c): the
    /// byte-addressed twin of [`Place::Raw`], with the same rules (byte 0 is the allocation's first element, a misaligned or
    /// out-of-range offset is a typed trap, `elem` is a whole number of bytes and need not be the allocation's type). The race
    /// detector sees every allocation element the bytes touch. An element is initialized once a store has covered all of its
    /// bytes; a load of an element not yet fully covered is the usual uninitialized-read trap (so a byte-wise fill of a wider
    /// element never initializes it: conservative). `Constant` and `Tensor` allocations are refused. Taken by `Load`, `Store`,
    /// `MaskedLoad` and `MaskedStore`; a packed value is a vector access, as for [`Place::Raw`].
    AllocRaw {
        /// Index into [`KernelFn::allocs`].
        alloc: u32,
        /// An integer expression: the byte offset from the allocation's first element.
        byte_offset: ScalarExpr,
        /// The type of the value accessed.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
    },
    /// The element `offset` elements past the pointer in local `local` (ROADMAP U9c; `docs/design-u9c-place-ptr.md`). Taken
    /// by `Load`, `Store`, `MaskedLoad` and `MaskedStore`. A load needs every base the local can be set to to be readable, a
    /// store every one writable.
    Ptr {
        /// A pointer local.
        local: u32,
        /// An integer expression: elements past the pointer.
        offset: ScalarExpr,
    },
    /// The `elem`-typed value at **byte** `byte_offset` past the pointer in local `local` (ROADMAP U107): a typed **read** through a
    /// byte pointer, the `*(const elem*)((const char*)p + byte_offset)` of C. Taken by `Load` only: a store, a masked access, an atomic and
    /// a copy through it are refused by name. The offset is never masked, rounded or aligned: it is added to the pointer's own byte
    /// position as written, and an access that is not a multiple of `elem`'s size from its buffer's start (misaligned) or that
    /// leaves the buffer is a typed trap, never UB. `elem` is a scalar of a whole number of bytes and need not be the pointer's
    /// own pointee type. The pointer must name a readable base; the host's naming of that base stays host-side
    /// ([`KernelArg::Ptr`](crate::oracle::kernel_eval::KernelArg)). No emitter lowers it yet: each declines by name.
    PtrBytes {
        /// A pointer local.
        local: u32,
        /// An integer expression: bytes past the pointer.
        byte_offset: ScalarExpr,
        /// The type of the value read.
        #[serde(with = "crate::text::ek")]
        elem: ElementKind,
    },
    /// Element `index` (an `I32`) of the tile value `tile` ([`KernelFn::tiles`], [`crate::kernel_tile_value`]): rewritten into
    /// its allocation element before the kernel is checked or run. A `Load` or a `Store` only.
    Tile {
        /// Index into [`KernelFn::tiles`].
        tile: u32,
        /// The element of the tile.
        index: ScalarExpr,
    },
    /// Element `index` (an `I32`) of the view `view` ([`KernelFn::views`]): rewritten into its allocation element
    /// before the kernel is checked or run. A `Load` or a `Store` only. See [`crate::kernel_view`].
    View {
        /// Index into [`KernelFn::views`].
        view: u32,
        /// The element of the view.
        index: ScalarExpr,
    },
    /// The element at flat `index` of the `Shared` allocation `alloc` **of another block of this block's cluster**
    /// (distributed shared memory: PTX `mapa`, ROADMAP U12 slice 1). `block` is an integer expression: the rank of
    /// the block inside its cluster, `x` fastest (`%cluster_ctarank`), so `0..cluster x * y * z`; the rank of this very
    /// block names its own array. The kernel's launch must name cluster dimensions. A peer access is ordered like any
    /// other access to `Shared` memory: by a `Cluster` barrier or a cluster-scope release/acquire pair; unordered, it is
    /// a data race. `Load`, `Store`, `AtomicRmw` and `AtomicCas` take it; `CopyAsync` does not.
    ClusterPeer {
        /// Index into [`KernelFn::allocs`]; a `Shared` allocation.
        alloc: u32,
        /// An integer expression: the rank of the owning block inside the cluster.
        block: ScalarExpr,
        /// An integer expression: the flat element index in that block's array.
        index: ScalarExpr,
    },
    /// The element of buffer parameter `buffer` at `coords` **on another device** of a multi-device launch (ROADMAP
    /// U12 slice 2): every device holds its own copy of each buffer, and this names the copy of device `device`, an
    /// integer expression in `0..LaunchShape::devices` (the rank of the running device names its own copy). The
    /// launch must span more than one device. A cross-device access is ordered only by a `System`-scope barrier or a
    /// `System`-scope release/acquire pair; unordered, it is a data race. `Load`, `Store`, `AtomicRmw` and `AtomicCas`
    /// take it; `CopyAsync` does not.
    Peer {
        /// Index into [`KernelFn::params`]; a buffer.
        buffer: u32,
        /// An integer expression: the rank of the device that owns the copy.
        device: ScalarExpr,
        /// One integer expression per axis.
        coords: Vec<ScalarExpr>,
    },
    /// The element of buffer parameter `buffer` at `coords` **on every device at once** (ROADMAP U12 slice 3; PTX
    /// `multimem`, one multicast address for the same buffer on all devices). Only two statements take it: a `Store`
    /// (`multimem.st`) writes the value to every device's copy, and an `AtomicRmw` (`multimem.red`) combines the value
    /// into every device's copy. The launch must span more than one device. A `Store` is admitted for `I32`, `U32`,
    /// `F32`, `F16` and `Bf16`. An `AtomicRmw` must have a `scope` of `Block`, `Cluster`, `Device` or `System` (`.cta`, `.cluster`,
    /// `.gpu`, `.sys`), an `order` of `Relaxed` or `Release` (`.relaxed`, `.release`) and no `old` (`multimem.red` has no destination
    /// operand); its op and element are `Add`, `Min` or `Max` on `I32`/`U32`, or `Add` on `F32`, `F16` and `Bf16`
    /// (the PTX ISA's `.redop` for a float is `.add` only). A `MulticastLoadReduce` also takes 64-bit integers and `F64` `Add`
    /// (ROADMAP U24). A `Load`, `AtomicCas` or `CopyAsync` is refused (a reducing read is a [`Stmt::MulticastLoadReduce`]). Each device's copy is
    /// ordered like any cross-device access: by a `System` barrier or a `System`-scope release/acquire pair, and an
    /// unordered access is a data race. Float `Add` order across devices is unspecified in a band, as a float atomic's.
    Multicast {
        /// Index into [`KernelFn::params`]; a buffer.
        buffer: u32,
        /// One integer expression per axis.
        coords: Vec<ScalarExpr>,
    },
}

/// What a [`Stmt::LaneFact`] states about neighbouring lanes of an aligned run.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaneRelation {
    /// `x(lane + 1) == x(lane) + 1` (Triton `max_contiguous`).
    Contiguous,
    /// `x(lane + 1) == x(lane)` (Triton `max_constancy`).
    Constant,
}

/// A scheduling hint of [`Stmt::ScheduleHint`] (ROADMAP U55): carried with no semantics, as the [`Unroll`] hint is. The masks are
/// opaque `u32` values passed through to the target's scheduling control; this crate never interprets them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScheduleHint {
    /// A barrier to the compiler's instruction scheduler (AMD `schedule_barrier(mask)` / `sched_barrier`): which instruction classes
    /// the scheduler may move across this point, as the target defines `mask`.
    Barrier {
        /// The target's instruction-class mask, passed through.
        mask: u32,
    },
    /// A scheduling group (AMD `schedule_group_barrier(mask, size, id)`): `size` instructions of the classes in `mask`, in group `id`.
    GroupBarrier {
        /// The target's instruction-class mask, passed through.
        mask: u32,
        /// Instructions in the group (at least 1).
        size: u32,
        /// The group's id, as the target defines it.
        id: u32,
    },
    /// Compiler attributes of the innermost enclosing [`Stmt::For`] or [`Stmt::While`] (Triton `tl.range` / `condition` attributes).
    /// It stands in that loop's body; outside a loop it is refused. Like every hint it changes no result.
    Loop {
        /// The software pipeline stage count of this loop (`num_stages`); 0 is refused.
        stages: Option<u32>,
        /// Flatten the loop nest (`flatten`).
        flatten: bool,
        /// Do not buffer the loop-carried accumulator once per stage (`disallow_acc_multi_buffer`).
        disallow_acc_multi_buffer: bool,
        /// Do not hoist invariant code out of this loop (`disable_licm`).
        disable_licm: bool,
    },
    /// The innermost enclosing [`Stmt::For`] or [`Stmt::While`] is a warp-specialized loop (Triton `tl.range(warp_specialize=True)`):
    /// the target may split the loop body across warp partitions. Same placement rule as [`Loop`](Self::Loop): it stands in a loop
    /// body and is refused outside one. It states no partition, count or register budget, and changes no result: the oracle and
    /// `unpopped-cpu-c` ignore it. A separate variant so `Loop` keeps its fields.
    LoopWarpSpecialize,
    /// Interleave the block's subgroups in `phases` staggered phases, so that while one phase waits on memory another does
    /// arithmetic (ThunderKittens on AMD, "ping-pong" wave scheduling). Which subgroup is in which phase is the target's
    /// choice. It adds no synchronisation: nothing may rely on one phase running before another. `phases` below 2 is
    /// refused.
    Interleave {
        /// The number of phases (at least 2).
        phases: u32,
    },
}

/// The unroll hint of a [`Stmt::For`] (ROADMAP U18): a request to the emitter, never a meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Unroll {
    /// No hint.
    #[default]
    None,
    /// Unroll completely (`#pragma unroll`).
    Full,
    /// Unroll by this factor (`#pragma unroll N`); 0 is refused.
    Count(u32),
}

/// The cache operator of a [`Stmt::CopyAsync`] (ROADMAP U13): a hint, never a meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CacheHint {
    /// None given.
    #[default]
    Auto,
    /// Cache at all levels (`cp.async.ca`).
    All,
    /// Cache at L2 only (`cp.async.cg`); 16-byte copies only.
    Global,
}

/// Which dimension of a `Wgmma` operand tile is contiguous (`wgmma`'s `imm-trans-a` / `imm-trans-b`; PTX ISA 9.5
/// 9.7.17.5.1.2: "If the argument imm-trans-a / imm-trans-b ... is 0, then K-major is used ... If the value of
/// argument imm-trans-a is 1 then M-major is used for matrix A. If the value of the argument imm-trans-b is 1, then
/// N-major is used for matrix B"). Transposed operands exist for 16-bit element types only.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Major {
    /// `K` is the contiguous dimension (`imm-trans` 0).
    #[default]
    K,
    /// `M` (for `A`) or `N` (for `B`) is the contiguous dimension (`imm-trans` 1).
    MN,
}

/// The swizzle mode of a shared-memory matrix (the PTX matrix-descriptor swizzle field; the descriptor's own wire codes
/// are the emitter's). **Only `None` is built**: the XOR the others apply is not yet confirmed against the ISA figures
/// (`docs/design-wgmma-descriptors.md`, slice 2), and the checker refuses the rest.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Swizzle {
    /// No swizzle (the "interleave" layouts).
    #[default]
    None,
    /// 32-byte swizzle.
    B32,
    /// 64-byte swizzle.
    B64,
    /// 128-byte swizzle.
    B128,
}

/// How the elements of one `Wgmma` operand tile (`MN` rows of 16 `K` values) sit in its `Shared` allocation.
///
/// `RowMajor` is what the statement meant before this field: row `mn` is 16 contiguous elements. It is **not a layout the
/// PTX matrix descriptor can read** (a core matrix is 8 rows x 16 bytes packed), so it is for the oracle only and an
/// emitter for hardware refuses it. `Canonical` is the PTX canonical layout (PTX ISA 9.5 9.7.17.5.1.2.1.3, CuTe notation,
/// `T = 8` for a 16-bit element): K-major `((8,m),(T,2)):((1T,SBO),(1,LBO))`, MN-major
/// `((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))`, with `LBO` and `SBO` in **bytes**, as the descriptor carries them.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OperandLayout {
    /// Row `mn` is 16 contiguous elements (oracle only).
    #[default]
    RowMajor,
    /// The PTX canonical layout.
    Canonical {
        /// The contiguous dimension.
        major: Major,
        /// The swizzle mode (only `None` is built).
        swizzle: Swizzle,
        /// The leading dimension byte offset. `None` where the ISA says it is not used (a swizzled K-major operand).
        lbo: Option<u32>,
        /// The stride dimension byte offset.
        sbo: u32,
    },
}

impl Swizzle {
    /// `B` of the PTX `Swizzle<B,4,3>` (0 none, 1 for 32B, 2 for 64B, 3 for 128B): the number of address bits XORed.
    const fn bits(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 1,
            Self::B64 => 2,
            Self::B128 => 3,
        }
    }

    /// The bytes after which the swizzle pattern repeats (1024 / 512 / 256 for 128B / 64B / 32B; 16 for none): a tile
    /// start must be a multiple of this for the descriptor's base offset to be 0 (PTX ISA 9.5 9.7.17.5.1.2.2).
    #[must_use]
    pub const fn pattern_bytes(self) -> u32 {
        match self {
            Self::None => 16,
            other => 128 << other.bits(),
        }
    }
}

impl OperandLayout {
    /// The element offset of `(mn, k)` from the tile's first element, for a 16-bit element, or `None` when a `Canonical`
    /// layout lacks the offset it needs (`lbo` for no swizzle or MN-major). `mn` is the row of `A` / `B`, `k < 16`.
    ///
    /// The canonical layout (PTX ISA 9.5 9.7.17.5.1.2.1.3, `T = 8`, `s = 2^B`): K-major `((8,m),(T,2)):((sT,SBO),(1,T))`
    /// swizzled (`(1T,SBO),(1,LBO)` with no swizzle), MN-major `((T,s,m),(8,k)):((1,T,LBO),(sT,SBO))` swizzled
    /// (`((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))` with no swizzle); then `Swizzle<B,4,3>` on the **byte** address, which XORs
    /// address bits `[4, 4+B)` with bits `[7, 7+B)` (read from PTX Figures 159-168, `docs/design-wgmma-descriptors.md`
    /// section 5c). The tile start is taken to be pattern-aligned (the checker requires it), so the XOR on the offset
    /// is the XOR on the address.
    #[must_use]
    pub fn element_offset(&self, mn: usize, k: usize) -> Option<usize> {
        self.element_offset_sized(mn, k, 2)
    }

    /// [`Self::element_offset`] for an element of `elem_bytes` bytes (1 for the 8-bit floats, 2 for the 16-bit kinds): the
    /// 16-byte core-matrix row holds `T = 16 / elem_bytes` elements (PTX ISA 9.5: `T = 128 / sizeof_bits`, so 16 for 8-bit),
    /// and `k` runs to `2T` (32 for 8-bit). `RowMajor` is `mn * 2T + k`. The XOR works on the byte address, so a swizzled
    /// 8-bit offset is XORed in bytes (an element is a byte).
    #[must_use]
    pub fn element_offset_sized(&self, mn: usize, k: usize, elem_bytes: usize) -> Option<usize> {
        let t = 16 / elem_bytes;
        match *self {
            Self::RowMajor => Some(mn * 2 * t + k),
            Self::Canonical {
                major,
                swizzle,
                lbo,
                sbo,
            } => {
                let sbo = sbo as usize / elem_bytes;
                let s = 1usize << swizzle.bits();
                let pre = match (major, swizzle) {
                    (Major::K, Swizzle::None) => {
                        let lbo = lbo? as usize / elem_bytes;
                        (mn % 8) * t + (mn / 8) * sbo + k % t + (k / t) * lbo
                    }
                    (Major::MN, Swizzle::None) => {
                        let lbo = lbo? as usize / elem_bytes;
                        mn % t + (mn / t) * sbo + (k % 8) * t + (k / 8) * lbo
                    }
                    (Major::K, _) => (mn % 8) * (s * t) + (mn / 8) * sbo + k,
                    (Major::MN, _) => {
                        let lbo = lbo? as usize / elem_bytes;
                        mn % t
                            + ((mn / t) % s) * t
                            + (mn / (t * s)) * lbo
                            + (k % 8) * (s * t)
                            + (k / 8) * sbo
                    }
                };
                let byte = pre * elem_bytes;
                let swizzled = byte ^ (((byte >> 7) & (s - 1)) << 4);
                Some(swizzled / elem_bytes)
            }
        }
    }
}

/// The default `m` of a [`Stmt::Tcgen05Mma`]: 128.
const fn default_tcgen05_m() -> u32 {
    128
}

/// A sequence of statements; a block opens a scope.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Block(pub Vec<Stmt>);

/// Which way a [`Stmt::GridRegisters`] moves registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GridRegisterOp {
    /// Ask the grid's pool for registers. The pool may refuse.
    Take {
        /// The `U32` local, declared by the statement, that receives 1 when the registers were granted, else 0.
        granted: u32,
    },
    /// Return registers to the grid's pool.
    Give,
}

/// The register a [`Stmt::ReadCounter`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HardwareCounter {
    /// The id of the streaming multiprocessor the thread is on, a `U32` (PTX `%smid`). It may change while a thread runs.
    SmId,
    /// The number of streaming multiprocessors on the device, a `U32` (PTX `%nsmid`). The same for every thread. It is a bare
    /// number: nothing in Unpopped derives a grid, slice or iteration count from it.
    SmCount,
    /// The per-multiprocessor cycle counter, a `U64` (PTX `%clock64`).
    Clock,
    /// The device-wide nanosecond timer, a `U64` (PTX `%globaltimer`).
    GlobalTimer,
}

impl HardwareCounter {
    /// The type of the value read.
    pub fn result_type(self) -> unpopped_vocab::ElementKind {
        match self {
            Self::SmId | Self::SmCount => unpopped_vocab::ElementKind::U32,
            Self::Clock | Self::GlobalTimer => unpopped_vocab::ElementKind::U64,
        }
    }
}

/// One part of a [`Stmt::Print`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PrintPart {
    /// Literal text, with no format directives: a `%` is a `%`.
    Text(String),
    /// A scalar value (a packed value is printed lane by lane).
    Value(ScalarExpr),
}

/// How a [`Stmt::Sample`] combines texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SampleFilter {
    /// The one texel the coordinate falls in.
    Nearest,
    /// Linear interpolation between neighbouring texel centres.
    Linear,
}

/// What a [`Stmt::ReleaseAsyncGlobal`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReleaseAsyncKind {
    /// Write the values.
    Store,
    /// Add the value into the element.
    Add,
}

/// What a [`Stmt::SurfaceStore`] does with an out-of-bounds coordinate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceBoundary {
    /// An execution trap.
    Trap,
    /// The store goes to the nearest surface location.
    Clamp,
    /// The store is dropped.
    Zero,
}

/// What a [`Stmt::ImageQuery`] asks of an image (a buffer parameter read through [`Stmt::Sample`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImageQueryKind {
    /// The number of texels along dimension `axis`, counting from 0 in the buffer's coordinate order (`axis` is below the
    /// buffer's rank).
    Size(u8),
    /// The number of mip levels. An image here has one level, so this is always 1; a mip chain is not modelled.
    Levels,
}

/// What an index outside the buffer names in a [`Stmt::Sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SampleAddress {
    /// The nearest edge texel.
    Clamp,
    /// The index modulo the extent.
    Wrap,
}

/// What a [`Stmt::MbarCluster`] does to each barrier it reaches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MbarClusterOp {
    /// `mbarrier.arrive` (release); with `tx`, `mbarrier.arrive.expect_tx`, which first adds that many bytes to the
    /// transaction count. A `U32` expression.
    Arrive {
        /// Bytes to expect.
        tx: Option<ScalarExpr>,
    },
    /// `mbarrier.expect_tx`: add `bytes` (a `U32` expression) to the transaction count.
    ExpectTx {
        /// How many bytes to expect.
        bytes: ScalarExpr,
    },
    /// `mbarrier.complete_tx`: subtract `bytes` (a `U32` expression) from the transaction count.
    CompleteTx {
        /// The bytes that landed.
        bytes: ScalarExpr,
    },
}

/// Which blocks of the cluster a [`Stmt::MbarCluster`] reaches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MbarClusterTarget {
    /// One block, by its cluster rank (an integer expression): the address is `mapa` of `bar` into that block, and the
    /// instruction is spelled `.shared::cluster`.
    Block(ScalarExpr),
    /// Every block whose bit is set in this `U32` mask, bit `i` for cluster rank `i`
    /// (`.shared::cluster.multicast::cluster::32b`, which PTX supports on `sm_107f` and its family only).
    Mask(ScalarExpr),
}

/// The `.shape` of a [`Stmt::Tcgen05Ld`] or [`Stmt::Tcgen05St`] (PTX ISA 9.5 9.7.18.2.3, Figures 186-190): which
/// tensor-memory cells each thread of a warp moves. A shape is `lanes x bits-per-lane`; a lane cell is 32 bits.
///
/// A warp reaches its own 32 lanes. A 16-lane shape names one half of them (`upper`: the second 16). `.num`, the
/// statement's `count`, repeats the base shape along the columns, and repetition `k`'s registers follow repetition
/// `k - 1`'s. (The PTX figures draw one repetition of `.16x128b` and `.16x256b`; the order of further ones is read by
/// analogy with `.32x32b` and `.16x64b`, whose figures draw two.) Lane bases other than 0 and 16 are not modelled.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TmemShape {
    /// `.32x32b`: thread `t` has lane `t`, one register per column.
    #[default]
    L32B32,
    /// `.16x64b`: thread `t` has lane `8 (t % 2) + t / 4`; one register, column `(t / 2) % 2` of the two.
    L16B64 {
        /// The second 16 lanes of the warp's 32.
        upper: bool,
    },
    /// `.16x128b`: register `h` of two is lane `8 h + t / 4`, column `t % 4` of the four.
    L16B128 {
        /// The second 16 lanes of the warp's 32.
        upper: bool,
    },
    /// `.16x256b`: registers `2h` and `2h + 1` of four are lane `8 h + t / 4`, columns `2 (t % 4)` and the next.
    L16B256 {
        /// The second 16 lanes of the warp's 32.
        upper: bool,
    },
    /// `.16x32bx2`: two `.16x32b` accesses. Threads 0 to 15 have lane `t` at the address; threads 16 to 31 have
    /// lane `t - 16` at the address plus `immHalfSplitoff`, given here as its two parts.
    L16B32X2 {
        /// The second 16 lanes of the warp's 32 for the first access.
        upper: bool,
        /// The lane part of `immHalfSplitoff`.
        split_lanes: u32,
        /// The column part of `immHalfSplitoff`.
        split_cols: u32,
    },
}

impl TmemShape {
    /// Whether this is `.32x32b`, the default, which stored kernels leave out.
    pub fn is_default(&self) -> bool {
        *self == TmemShape::L32B32
    }

    /// Registers each thread moves per repetition.
    pub fn registers(self) -> u32 {
        match self {
            TmemShape::L16B128 { .. } => 2,
            TmemShape::L16B256 { .. } => 4,
            _ => 1,
        }
    }

    /// Columns of a lane one repetition covers.
    pub fn columns(self) -> u32 {
        match self {
            TmemShape::L32B32 | TmemShape::L16B32X2 { .. } => 1,
            TmemShape::L16B64 { .. } => 2,
            TmemShape::L16B128 { .. } => 4,
            TmemShape::L16B256 { .. } => 8,
        }
    }

    /// The largest `.num` (PTX ISA 9.5 Table 61).
    pub fn max_count(self) -> u32 {
        match self {
            TmemShape::L16B128 { .. } => 64,
            TmemShape::L16B256 { .. } => 32,
            _ => 128,
        }
    }

    /// The `(lane, column)` of register `r` of thread `t` (0 to 31 in its warp), counted from the warp's first lane
    /// and the statement's `col`. `r` runs over `registers() * count`.
    pub fn cell(self, t: u32, r: u32) -> (u32, u32) {
        let base = |upper: bool| if upper { 16 } else { 0 };
        let first = (r / self.registers()) * self.columns();
        let h = r % self.registers();
        match self {
            TmemShape::L32B32 => (t, first),
            TmemShape::L16B64 { upper } => (base(upper) + 8 * (t % 2) + t / 4, first + (t / 2) % 2),
            TmemShape::L16B128 { upper } => (base(upper) + 8 * h + t / 4, first + t % 4),
            TmemShape::L16B256 { upper } => (
                base(upper) + 8 * (h / 2) + t / 4,
                first + 2 * (t % 4) + h % 2,
            ),
            TmemShape::L16B32X2 {
                upper,
                split_lanes,
                split_cols,
            } => match t.checked_sub(16) {
                None => (base(upper) + t, first),
                Some(u) => (base(upper) + split_lanes + u, split_cols + first),
            },
        }
    }
}

/// The `.red` of a [`Stmt::Tcgen05Ld`]: `tcgen05.ld.red.{min,max}{.abs}{.NaN}`. Each thread reduces the values it
/// loaded (all of its registers, over every repetition) to one and writes it to element 0 of `dst`, a `Private`
/// allocation of the tensor element type.
///
/// With `f32` elements `.abs` takes the absolute value of each before comparing, and a NaN is skipped unless `nan`
/// (`.NaN`), when any NaN makes the result NaN; all NaN gives NaN either way. `i32` and `u32` elements take neither
/// modifier. Equal values (`-0.0` and `0.0`) keep the first. Only an NVIDIA emitter lowers it, and none does yet:
/// the interpreter models it and every other target refuses it by name.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tcgen05Reduce {
    /// `.max` (`true`) or `.min`.
    pub max: bool,
    /// `.abs`.
    #[serde(default)]
    pub abs: bool,
    /// `.NaN`.
    #[serde(default)]
    pub nan: bool,
    /// The `Private` allocation whose element 0 receives the result.
    pub dst: u32,
}

/// The `.spcompress` of a [`Stmt::Tcgen05Ld`] (PTX ISA 9.5 9.7.18.8.3): `tcgen05.ld.spcompress.sync.aligned.32x32b
/// .x<count>.{min,max}.sp::2:4{.abs}.f32.b2`. Each thread cuts the `count` `f32` values it loads into groups of four
/// consecutive columns and keeps two of each group: the two largest (`max`) or smallest (`min`), by magnitude with
/// `abs`. The kept values go to `dst` of the load in the order of their column, `count / 2` of them, and for each kept
/// value a 2-bit index (its position 0 to 3 in the group) to `mdata`, kept value `j` in the two bits from bit
/// `2 (j % 16)` of element `j / 16`, so `ceil(count / 32)` words. `-0.0` orders below `+0.0`; a NaN is always kept, and with
/// more than two NaNs in a group the first two. **PTX leaves which of tied values is kept
/// implementation-specific; the oracle keeps the lower column, so do not rely on it.** PTX gives the placement of a
/// 4-bit index (Figure 43) and not of a 2-bit one; the 2-bit packing here is that figure's order with the field
/// narrowed. Only an NVIDIA emitter lowers it, and none does yet: the interpreter models it, every other target
/// refuses it by name. A sparse MMA consuming the result is not modelled.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tcgen05Compress {
    /// `.max` (`true`) or `.min`: which two of four are kept.
    pub max: bool,
    /// `.abs`: compare magnitudes. The kept values are stored as loaded.
    #[serde(default)]
    pub abs: bool,
    /// The `Private` allocation of `U32` elements receiving the indices (at least `ceil(count / 32)`).
    pub mdata: u32,
}

/// The `.shape`, with the `.multicast` it requires, of a [`Stmt::Tcgen05Cp`] (PTX ISA 9.5 9.7.18.9.2). A shape is
/// `lanes x bits-per-lane` of tensor memory (9.7.18.2.3), so a 256-bit shape fills 8 columns and a 128-bit one 4.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Tcgen05CpShape {
    /// `.128x256b`.
    L128B256,
    /// `.128x128b`.
    L128B128,
    /// `.4x256b`.
    L4B256,
    /// `.64x128b.warpx2::02_13`: multicast to warp pairs, warps 0 and 2 and warps 1 and 3.
    L64B128Pairs02And13,
    /// `.64x128b.warpx2::01_23`: multicast to warp pairs, warps 0 and 1 and warps 2 and 3.
    L64B128Pairs01And23,
    /// `.32x128b.warpx4`: multicast to all four warps.
    L32B128Warpx4,
}

impl Tcgen05CpShape {
    /// The tensor-memory columns (32 bits each) the shape fills.
    #[must_use]
    pub const fn columns(self) -> u32 {
        match self {
            Self::L128B256 | Self::L4B256 => 8,
            Self::L128B128
            | Self::L64B128Pairs02And13
            | Self::L64B128Pairs01And23
            | Self::L32B128Warpx4 => 4,
        }
    }
}

/// The decompression a [`Stmt::Tcgen05Cp`] applies on the way: `.b8x16` from a packed source format (PTX ISA 9.5
/// 9.7.18.9.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Tcgen05CpUnpack {
    /// `.b8x16.b4x16_p64`: sixteen 4-bit elements and 8 bytes of padding become sixteen 8-bit elements.
    From4Bit,
    /// `.b8x16.b6x16_p32`: sixteen 6-bit elements and 4 bytes of padding become sixteen 8-bit elements.
    From6Bit,
}

impl Tcgen05CpUnpack {
    /// Bits of one packed element: 4 or 6.
    pub const fn element_bits(self) -> usize {
        match self {
            Self::From4Bit => 4,
            Self::From6Bit => 6,
        }
    }

    /// Bytes of data in one packed 16-byte source word (the rest is padding): 8 or 12.
    pub const fn data_bytes(self) -> usize {
        16 * self.element_bits() / 8
    }
}

/// Which block-scaled `.kind` a [`Stmt::Tcgen05Mma`] runs (PTX ISA 9.5 9.7.18.10.7, Tables 70 and 71).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Tcgen05ScaleKind {
    /// `.kind::mxf8f6f4`: `K` is 32, `scale_vec::1X` (`.block32`), the scale type `F8E8M0`; the operands are 8-bit floats or
    /// FP4 in the padded 16-byte slots a `CopyUnpack` writes, as for the unscaled `.kind::f8f6f4`. PTX also gives this kind
    /// a `K = 64` form whose block size its text states two ways (32 and `K`); it is not built.
    Mxf8f6f4,
    /// `.kind::mxf4`: `K` is 64, 96 or 128, FP4 `A` and `B` packed two to a byte with no padding (PTX ISA 9.5
    /// 9.7.18.10.4.6), one scale per 32 `k` (`.block32`: `scale_vec::2X` at `K = 64`, three or four scales above), the
    /// scale type `F8E8M0`.
    Mxf4,
    /// `.kind::mxf4nvf4`: `K` is 64, 96 or 128, packed FP4 as [`Tcgen05ScaleKind::Mxf4`], one scale per 32 `k` (`.block32`)
    /// or per 16 (`.block16`), the scale type `F8E8M0`, `F8UE4M3` or `F8UE5M3`.
    Mxf4Nvf4,
}

/// `A` of a [`Stmt::Tcgen05Mma`] read from tensor memory (`[a-tmem]`, PTX ISA 9.5 9.7.18.10.10.1): the `U32` `Tensor`
/// allocation `alloc` from column `col` (an integer expression). Admitted: the dense one-block form (`m` 128, `d_lane` 0)
/// of `.kind::f16` (`F16` or `Bf16` operands, an `F32` accumulator), row-major, not block-scaled and not negated through
/// a layout. Each lane holds one row of `A`, its 16 elements packed two to a 32-bit column, K ascending, the even element
/// in the low half (one source: CUTLASS `mma_traits_sm100_frag.hpp`, `tmem_frg` with a 16-bit value in a 16-bit
/// storage; the PTX ISA text states no packing for a 16-bit `A`). The allocation must be at least `col + 8` columns: the
/// checker refuses a constant `col` outside that, and takes any other expression as the emitter's bound. The statement's
/// `a` place must be index 0 of the same allocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tcgen05ATmem {
    /// The `Tensor` allocation (index into [`KernelFn::allocs`]) holding `A`.
    pub alloc: u32,
    /// The first column of `A`. An integer expression.
    pub col: ScalarExpr,
}

/// The collector-buffer usage of `A` in a [`Stmt::Tcgen05Mma`] (`.collector::a::fill`, `::use`, `::lastuse`, `::discard`,
/// PTX ISA 9.5 9.7.18.10.10.1). It is a hint about a buffer that caches `A`: `Fill` reads `A` into it, `Use` reads it from
/// there (a previous `Fill` must still be valid), `LastUse` reads it and then lets it go, `Discard` lets it go. No form of
/// `Tcgen05Mma` here is `.ws`; the `.ws` collector forms are not built (ROADMAP U117). The checker applies no shape
/// restriction to the usage: it is admitted on every non-`.ws` shape the statement admits, and `Discard` is the default,
/// so `Some(Discard)` and `None` are one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tcgen05CollectorOp {
    /// `.collector::a::fill`.
    Fill,
    /// `.collector::a::use`.
    Use,
    /// `.collector::a::lastuse`.
    LastUse,
    /// `.collector::a::discard`, the default.
    Discard,
}

/// The block-scaling operands of a [`Stmt::Tcgen05Mma`] (PTX ISA 9.5 9.7.18.10.7): `D = (A * scale_A) . (B * scale_B) + D`,
/// the scale matrices living in tensor memory. Each row of `A` and each column of `B` is cut into `vec` chunks of
/// `K / vec` elements and chunk `c` of a row (column) is multiplied by the row's (column's) scale `c`.
///
/// **Layout read from the figures of 9.7.18.10.7 (Figures 237 to 278):** in the 32-lane form tensor-memory word
/// `(lane l, column sfa_col + c)` holds the scale of row `32 c + l` of `A` (`c` in 0..4, so lanes 32 and up hold nothing
/// the instruction reads) and word `(lane l, column sfb_col + c)` the scale of column `32 c + l` of `B` (`c` in 0..8,
/// `n / 32` rounded up columns). With [`Tcgen05BlockScale::sfa_128_lane`] (`sm_107f`; `A` only) word
/// `(lane r, column sfa_col)` holds the scale of row `r`. Within a word the scales of a row are consecutive bytes from
/// byte `sfa_id` (`sfb_id`); the `vec` bytes from there that pass the end of the word continue at byte 0 of the word one
/// column group further on: 4 columns on for `A` (1 in the 128-lane form), and for `B` 4 columns on for `n` up to 128 and
/// 8 above. The id is 0 to 3 for `vec` 1 or 3, 0 or 2 for `vec` 2 or 6 and 0 for `vec` 4 or 8. (PTX's instruction
/// descriptor table lists 0 or 2 for the FP4 kinds; its `K = 96` `.block32` figures show all four, which is what is
/// admitted.) The scale of `B` "needs to be duplicated to all 32 lane partitions" (PTX): the oracle traps
/// `KernelTrap::TmemMisuse` when the four partitions of a word it reads differ.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tcgen05BlockScale {
    /// The `.kind`.
    pub kind: Tcgen05ScaleKind,
    /// Scale factors per row of `A` and per column of `B`: `K / 32` (`.block32`; 1 for `.kind::mxf8f6f4`) or `K / 16`
    /// (`.block16`, `.kind::mxf4nvf4` only).
    pub vec: u32,
    /// The scale type: `F8E8M0` (`.ue8m0`), or for `.kind::mxf4nvf4` only also `F8UE4M3` (`.ue4m3`; with `.block32`
    /// it needs `sm_107f`) or `F8UE5M3` (`.ue5m3`; `sm_107f`).
    #[serde(with = "crate::text::ek")]
    pub scale_ty: ElementKind,
    /// The `Tensor` allocation (index into [`KernelFn::allocs`], 32-bit elements) holding the scale of `A`.
    pub sfa: u32,
    /// The first column of the scale of `A` in `sfa`. An integer expression.
    pub sfa_col: ScalarExpr,
    /// The byte offset of the scale of `A` in its tensor-memory word (`SFA_ID`).
    pub sfa_id: u32,
    /// The `Tensor` allocation holding the scale of `B`.
    pub sfb: u32,
    /// The first column of the scale of `B` in `sfb`. An integer expression.
    pub sfb_col: ScalarExpr,
    /// The byte offset of the scale of `B` in its word (`SFB_ID`).
    pub sfb_id: u32,
    /// `K` of the product: 32 for `.kind::mxf8f6f4`; 64, 96 (`sm_103a`, `sm_107a`) or 128 (`sm_107f`) for the FP4 kinds.
    pub k: u32,
    /// The 128-lane layout of the scale of `A` (`sm_107f`, instruction descriptor bit 26).
    pub sfa_128_lane: bool,
}

/// Where one leaf of a [`Stmt::StoreAggregate`] goes, or comes from in a [`Stmt::LoadGroup`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AggregateMember {
    /// Bytes from the start of the aggregate.
    pub offset: u32,
    /// The element type written there.
    #[serde(with = "crate::text::ek")]
    pub elem: ElementKind,
}

impl AggregateMember {
    /// A member of type `elem` at byte `offset`.
    #[must_use]
    pub fn new(offset: u32, elem: ElementKind) -> Self {
        Self { offset, elem }
    }
}

/// The mark of a [`Stmt::MarkedLoad`] or [`Stmt::MarkedStore`] (Slang row 11, Triton row 9). **NVIDIA only:** only an
/// NVIDIA emitter lowers a marked access. The reference interpreter and every other emitter refuse it by name, with no
/// emulation and no lowering to a plain access.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessMark {
    /// The access is made as written: it is not removed, merged with another access of the address, or answered from a
    /// value read earlier (CUDA and Triton `volatile`, PTX `ld.volatile`/`st.volatile`). On a buffer or a `Shared`
    /// allocation.
    Volatile,
    /// The access goes to memory that every thread of the device sees, not to a copy private to the issuing core
    /// (Slang and HLSL `globallycoherent`). It orders nothing else. On a buffer only.
    Coherent,
    /// A cache operator (Triton `cache_modifier`; PTX `ld.ca`, `st.wb` and the rest; ROADMAP U102): a performance hint,
    /// never a meaning. Which operators a load and a store take is in [`CacheOperator`]. On a buffer only.
    Cache(CacheOperator),
    /// An L1 eviction priority (Triton `eviction_policy`; PTX `.L1::evict_first` and the rest; ROADMAP U102): a
    /// performance hint, never a meaning. A load or a store takes any of them. On a buffer only. An access carries this
    /// or a cache operator, not both.
    Evict(L1Eviction),
    /// An L2 cache policy the program supplies (PTX `.L2::cache_hint` with a 64-bit cache-policy operand; ROADMAP
    /// U102, U101): a performance hint, never a meaning. An emitter builds the policy with `createpolicy.fractional`
    /// from the [`L2Hint`]. On a buffer element only (never a `Shared`
    /// one). An access carries this alone: it is not combined with a cache operator or an L1 priority, and the direct
    /// L2 qualifier of the 256-bit vector forms is not modelled. A [`Stmt::MarkedMaskedLoad`] does not take it.
    L2(L2Hint),
}

/// The cache operator of an [`AccessMark::Cache`] (PTX ISA 9.5 9.7.10.8 and .11).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheOperator {
    /// `.ca`, cache at all levels. A load only.
    All,
    /// `.cg`, cache at the global level and below. A load or a store.
    Global,
    /// `.cs`, streaming: likely to be accessed once. A load or a store.
    Streaming,
    /// `.lu`, last use. A load only.
    LastUse,
    /// `.cv`, do not cache, fetch again. A load only.
    Reload,
    /// `.wb`, write back at all levels. A store only.
    WriteBack,
    /// `.wt`, write through to system memory. A store only.
    WriteThrough,
}

impl CacheOperator {
    /// Whether a load takes this operator.
    #[must_use]
    pub fn on_load(self) -> bool {
        !matches!(self, Self::WriteBack | Self::WriteThrough)
    }

    /// Whether a store takes this operator.
    #[must_use]
    pub fn on_store(self) -> bool {
        matches!(
            self,
            Self::Global | Self::Streaming | Self::WriteBack | Self::WriteThrough
        )
    }
}

/// The cache level of a [`Stmt::Prefetch`], with the eviction priority of the L2 forms (PTX ISA 9.5 9.7.10.16). The
/// eviction priority takes only `evict_last` and `evict_normal`, and only at L2.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrefetchLevel {
    /// `.L1`.
    L1,
    /// `.L2`.
    L2,
    /// `.L2::evict_last`.
    L2EvictLast,
    /// `.L2::evict_normal`.
    L2EvictNormal,
}

/// An L2 eviction priority (ROADMAP U101): a performance hint, never a meaning. It is part of an [`L2Hint`] or an
/// [`L2Policy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum L2Eviction {
    /// `.L2::evict_normal`.
    Normal,
    /// `.L2::evict_unchanged`.
    Unchanged,
    /// `.L2::evict_first`.
    First,
    /// `.L2::evict_last`.
    Last,
}

/// What the accesses that do not get the primary priority of an [`L2Hint::Fraction`] or an [`L2Policy::Range`] get: the
/// two secondary priorities PTX allows (`createpolicy`, PTX ISA 9.5).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum L2Secondary {
    /// `.evict_unchanged`.
    Unchanged,
    /// `.evict_first`.
    First,
}

/// The share of accesses that get the primary priority of an [`L2Hint::Fraction`]: an `f32` in (0.0, 1.0], stored as its
/// bits so that equality and hashing are exact. [`L2Fraction::new`] is the only way to make one, deserialization included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct L2Fraction(u32);

impl L2Fraction {
    /// `None` unless `fraction` is greater than 0.0 and at most 1.0 (so never a NaN or an infinity).
    #[must_use]
    pub fn new(fraction: f32) -> Option<Self> {
        (fraction > 0.0 && fraction <= 1.0).then(|| Self(fraction.to_bits()))
    }

    /// The fraction.
    #[must_use]
    pub fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}

impl TryFrom<u32> for L2Fraction {
    type Error = &'static str;

    fn try_from(bits: u32) -> Result<Self, Self::Error> {
        Self::new(f32::from_bits(bits)).ok_or("an L2 fraction is greater than 0.0 and at most 1.0")
    }
}

impl From<L2Fraction> for u32 {
    fn from(f: L2Fraction) -> Self {
        f.0
    }
}

/// An L2 cache policy that names no address: what a marked load or store ([`AccessMark::L2`]) and a
/// [`Stmt::AtomicRmwL2`] take, and what an [`L2Policy::Hint`] holds. A performance hint, never a meaning.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum L2Hint {
    /// Every access gets this priority: `createpolicy.fractional` at fraction 1.0 with the default secondary priority.
    Priority(L2Eviction),
    /// A `fraction` of the accesses get `primary` and the rest `secondary` (`createpolicy.fractional`).
    Fraction {
        /// The priority of that share.
        primary: L2Eviction,
        /// The priority of the rest.
        secondary: L2Secondary,
        /// The share that gets `primary`.
        fraction: L2Fraction,
    },
}

impl From<L2Eviction> for L2Hint {
    fn from(p: L2Eviction) -> Self {
        Self::Priority(p)
    }
}

/// The L2 cache policy of a tensor-map copy (`Stmt::CopyTensor`, `Stmt::CopyTensorMulticast`, `Stmt::PrefetchTensor`,
/// `Stmt::CopyTensorStore`; ROADMAP U101): a performance hint, never a meaning. An emitter builds the policy register with
/// the matching `createpolicy` form (PTX ISA 9.5) and passes it as the `cache_policy` operand. The fabric-handle range
/// and the policy converted from a CUDA access property are not modelled.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum L2Policy {
    /// A policy that names no address.
    Hint(L2Hint),
    /// `createpolicy.range`: the addresses `[base, base + primary_bytes)`, the `total_bytes - primary_bytes` bytes after
    /// them and the same number before `base` take `primary` or `secondary` as PTX ISA 9.5 gives them; outside those
    /// ranges the priority is unspecified.
    Range {
        /// A global buffer element. Its address is taken; nothing is read from it.
        base: Place,
        /// The primary priority.
        primary: L2Eviction,
        /// The secondary priority.
        secondary: L2Secondary,
        /// The size of the range at `base`, in bytes. At most `total_bytes`.
        primary_bytes: u32,
        /// The size of the whole policy range, in bytes.
        total_bytes: u32,
    },
}

impl From<L2Eviction> for L2Policy {
    fn from(p: L2Eviction) -> Self {
        Self::Hint(L2Hint::Priority(p))
    }
}

/// The L1 eviction priority of an [`AccessMark::Evict`] (`.L1::...`; PTX ISA 9.5 9.7.10.8 and .11).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum L1Eviction {
    /// `.L1::evict_normal`.
    Normal,
    /// `.L1::evict_unchanged`.
    Unchanged,
    /// `.L1::evict_first`.
    First,
    /// `.L1::evict_last`.
    Last,
    /// `.L1::no_allocate`.
    NoAllocate,
}

/// A field of a tensor map and the value [`Stmt::TensorMapReplace`] gives it. `ord` is the dimension the value is for,
/// 0 to 4, fastest moving first. Exhaustive, because an emitter must spell each one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TensorMapField {
    /// `.rank`, a 32-bit integer: **one less than** the tensor's rank.
    Rank(ScalarExpr),
    /// `.box_dim`: the tile's size in one dimension, a 32-bit integer.
    BoxDim {
        /// The dimension.
        ord: u8,
        /// The new size.
        value: ScalarExpr,
    },
    /// `.global_dim`: the tensor's size in one dimension, a 32-bit integer.
    GlobalDim {
        /// The dimension.
        ord: u8,
        /// The new size.
        value: ScalarExpr,
    },
    /// `.global_stride`, a 64-bit integer.
    GlobalStride {
        /// The dimension.
        ord: u8,
        /// The new stride.
        value: ScalarExpr,
    },
    /// `.element_stride`, a 32-bit integer.
    ElementStride {
        /// The dimension.
        ord: u8,
        /// The new stride.
        value: ScalarExpr,
    },
    /// `.global_address`: point the map at element `offset` of buffer parameter `buffer`.
    GlobalAddress {
        /// The buffer parameter the map now describes.
        buffer: u32,
        /// The element the tensor starts at.
        offset: ScalarExpr,
    },
    /// `.elemtype`, an immediate 0 to 15 in the numbering of PTX ISA table 36 (not the driver API's).
    ElemType(u8),
    /// `.interleave_layout`, an immediate 0 to 2.
    InterleaveLayout(u8),
    /// `.swizzle_mode`, an immediate 0 to 4.
    SwizzleMode(u8),
    /// `.swizzle_atomicity`, an immediate 0 to 3.
    SwizzleAtomicity(u8),
    /// `.fill_mode`, an immediate: 0 zero fill, 1 NaN fill. With zero fill, an element of a tile load's bounding box that
    /// falls outside the tensor is loaded as 0 (PTX ISA 9.5 5.5.3.3, "Out of Boundary Access"). This field only sets the
    /// descriptor: the IR has no tensor-map tile load, so the interpreter runs no fill. The zero-filled partial copies it
    /// does run are a `CopyAsync` with `valid` and a masked load.
    FillMode(u8),
}

/// A statement. Exhaustive on purpose: a new statement breaks every consumer at compile time,
/// as a new `ScalarExpr` node does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    /// Declare `local` and initialize it; in scope for the rest of the block.
    Let {
        /// The local id.
        local: u32,
        /// Initial value.
        init: ScalarExpr,
    },
    /// Set the pointer local `local` (ROADMAP U9c). The first `SetPtr` in a scope declares it there; a later one in the
    /// same or a nested scope reassigns it.
    SetPtr {
        /// A local declared with [`LocalDecl::pointer`].
        local: u32,
        /// The new pointer.
        value: PtrExpr,
    },
    /// Store the pointer in local `from` into element `index` of the pointer array `array` (ROADMAP U104).
    StorePtr {
        /// A local declared with [`LocalDecl::pointer_array`].
        array: u32,
        /// An integer expression.
        index: ScalarExpr,
        /// A set pointer local of the array's pointee, in a space the array takes.
        from: u32,
    },
    /// Declare `local` (a `U64` scalar) as the address of the pointer in local `from`, in bytes (ROADMAP U104). Adding a
    /// multiple of the element size and converting back ([`PtrExpr::FromInt`]) moves by that many elements.
    PtrToInt {
        /// The local id.
        local: u32,
        /// A set pointer local.
        from: u32,
    },
    /// Declare `local` (a `Bool` scalar) as the comparison `op` of the pointer locals `lhs` and `rhs`, which point to the same
    /// element type (ROADMAP pointer group, piece 1). The result says nothing about either pointer's address space and no
    /// pass reads it to change a pointer.
    PtrCompare {
        /// The local id.
        local: u32,
        /// The comparison.
        op: PtrCompareOp,
        /// A set pointer local.
        lhs: u32,
        /// A set pointer local of the same pointee type.
        rhs: u32,
    },
    /// Declare `local` as the element at `place`.
    Load {
        /// The local id.
        local: u32,
        /// Where to read.
        place: Place,
    },
    /// Mutate a declared local.
    Assign {
        /// The local id.
        local: u32,
        /// New value (same type).
        value: ScalarExpr,
    },
    /// Write one element.
    Store {
        /// Where to write.
        place: Place,
        /// The value (the buffer's element type).
        value: ScalarExpr,
    },
    /// A [`Stmt::Load`] with an [`AccessMark`]. **NVIDIA only** (see [`AccessMark`]). The local is scalar, and may differ
    /// between threads whatever the place, since another thread may write it between their reads.
    MarkedLoad {
        /// The local id.
        local: u32,
        /// A buffer element, or for [`AccessMark::Volatile`] also a `Shared` allocation element.
        place: Place,
        /// What the access is marked as.
        mark: AccessMark,
    },
    /// A [`Stmt::Store`] with an [`AccessMark`]. **NVIDIA only** (see [`AccessMark`]). The value is scalar.
    MarkedStore {
        /// A buffer element, or for [`AccessMark::Volatile`] also a `Shared` allocation element.
        place: Place,
        /// The value (the buffer's element type).
        value: ScalarExpr,
        /// What the access is marked as.
        mark: AccessMark,
    },
    /// An atomic read of one element with a memory order (Slang `Atomic<T>.load`, CUDA `atomic_ref::load`, Triton
    /// `atomic_load`). **NVIDIA only:** only an NVIDIA emitter lowers it; the reference interpreter and every other
    /// emitter refuse it by name. The local may differ between threads.
    AtomicLoad {
        /// The local id (the element's type: an integer, `F32` or `F64`).
        local: u32,
        /// A buffer element or a `Shared` allocation element.
        place: Place,
        /// `Relaxed`, `Acquire` or `SeqCst`.
        order: MemoryOrder,
        /// The scope the atomicity holds at, as an [`Stmt::AtomicRmw`]'s.
        scope: Scope,
    },
    /// An atomic write of one element with a memory order. **NVIDIA only**, as [`Stmt::AtomicLoad`].
    AtomicStore {
        /// A buffer element or a `Shared` allocation element.
        place: Place,
        /// The value (the element's type: an integer, `F32` or `F64`).
        value: ScalarExpr,
        /// `Relaxed`, `Release` or `SeqCst`.
        order: MemoryOrder,
        /// The scope the atomicity holds at.
        scope: Scope,
    },
    /// Declare every local of group `group` from the aggregate `value` (ROADMAP U52, shape A1): its leaves, in order,
    /// initialize [`LocalGroup::locals`]. [`KernelFn::resolve_aggregates`] rewrites this into one [`Stmt::Let`] per
    /// local; `check_kernel` refuses a group the function has not, or a value with another number of leaves.
    LetGroup {
        /// Index into [`KernelFn::groups`].
        group: u32,
        /// An [`ScalarExpr::Aggregate`], or a `Select` of two.
        value: ScalarExpr,
    },
    /// Replace the value of the declared group `group`. Every leaf of `value` is evaluated before any local is written,
    /// so a value that reads the group (a swap of two fields) sees the old one. Rewritten as [`Stmt::LetGroup`] is.
    AssignGroup {
        /// Index into [`KernelFn::groups`].
        group: u32,
        /// An [`ScalarExpr::Aggregate`], or a `Select` of two.
        value: ScalarExpr,
    },
    /// Write the aggregate `value` to buffer `buffer`: leaf `i` goes to byte `byte_offset + members[i].offset` as a
    /// `members[i].elem`. `byte_offset` is a `U32`. The writes are separate, in member order, **not atomic**, and
    /// padding is not touched. `crate::block_layout::member_offsets` derives the offsets of a layout rule.
    /// [`KernelFn::resolve_aggregates`] rewrites this into one [`Stmt::Store`] to a [`Place::Raw`] per member.
    StoreAggregate {
        /// The buffer parameter.
        buffer: u32,
        /// Where the aggregate starts, in bytes.
        byte_offset: ScalarExpr,
        /// One per leaf of `value`.
        members: Vec<AggregateMember>,
        /// An [`ScalarExpr::Aggregate`], or a `Select` of two.
        value: ScalarExpr,
    },
    /// Declare every local of group `group` by reading buffer `buffer`: local `i` of the group is the `members[i].elem` at byte
    /// `byte_offset + members[i].offset` (ROADMAP U52, the load that mirrors [`Stmt::StoreAggregate`]). `byte_offset` is a
    /// `U32`. The reads are separate, in member order, **not atomic**, and padding is not read.
    /// [`KernelFn::resolve_aggregates`] rewrites this into one [`Stmt::Load`] from a [`Place::Raw`] per member; `check_kernel`
    /// refuses a group the function has not, or a member count that differs from the group's.
    LoadGroup {
        /// Index into [`KernelFn::groups`].
        group: u32,
        /// The buffer parameter.
        buffer: u32,
        /// Where the aggregate starts, in bytes.
        byte_offset: ScalarExpr,
        /// One per local of the group.
        members: Vec<AggregateMember>,
    },
    /// Declare the packed local `local`, lane `j` from the element `j * stride` past `place` along its last index (Mojo's
    /// masked and strided `SIMD` load). With a `mask`, a lane whose mask lane is zero is not read (no bounds check, no race
    /// record) and takes that lane of `fill`. Each lane is one scalar access, in lane order, with no alignment rule of its
    /// own; no wider access is implied. Rewritten into those accesses by [`KernelFn::resolve_aggregates`].
    LoadLanes {
        /// The packed local declared.
        local: u32,
        /// Lane 0: a buffer element, an allocation element or a view element.
        place: Place,
        /// The step between lanes, in elements, of the last index's type. 0 reads one element into every lane.
        stride: ScalarExpr,
        /// A packed local with the lanes of `local`; a lane is read when it is non-zero. Given together with `fill`.
        mask: Option<u32>,
        /// A packed local of the type of `local`, the value of the lanes the mask leaves out. Given together with `mask`.
        fill: Option<u32>,
    },
    /// Store lane `j` of the packed local `value` to the element `j * stride` past `place` along its last index, where lane
    /// `j` of `mask` is non-zero (every lane without one): the store twin of [`Stmt::LoadLanes`]. The lanes are written one
    /// at a time in lane order, so of two lanes naming one element the later one stays.
    StoreLanes {
        /// Lane 0.
        place: Place,
        /// The packed local stored.
        value: u32,
        /// The step between lanes, in elements, of the last index's type.
        stride: ScalarExpr,
        /// A packed local with the lanes of `value`.
        mask: Option<u32>,
    },
    /// Declare `local` as the element at `place` where `mask != 0`, and as `fill` where it is zero (ROADMAP R5.7 C4;
    /// PTX predicated `ld`, Triton `tl.load(mask, other)`, Mojo `masked_load(.., passthrough)`). Where the mask is false
    /// the memory is **not touched**: no bounds check, no race record, so an out-of-range index under a false mask is
    /// legal. `fill` has the element's type, and any value, not only zero.
    MaskedLoad {
        /// The local id.
        local: u32,
        /// Where to read when the mask holds.
        place: Place,
        /// The predicate: any scalar type, tested `!= 0`.
        mask: ScalarExpr,
        /// The value the local takes where the mask is false (the buffer's element type).
        fill: ScalarExpr,
    },
    /// A [`Stmt::MaskedLoad`] with an [`AccessMark`] the program supplies (a cache operator or an L1 eviction priority; a
    /// performance hint, never a meaning). **NVIDIA only:** only an NVIDIA emitter lowers it; the reference interpreter and
    /// every other emitter refuse it by name. A buffer element only.
    MarkedMaskedLoad {
        /// The local id.
        local: u32,
        /// Where to read when the mask holds (a buffer element).
        place: Place,
        /// The predicate: any scalar type, tested `!= 0`.
        mask: ScalarExpr,
        /// The value the local takes where the mask is false (the buffer's element type).
        fill: ScalarExpr,
        /// What the access is marked as: a [`AccessMark::Cache`] or [`AccessMark::Evict`].
        mark: AccessMark,
    },
    /// Write one element where `mask != 0`; where it is zero nothing happens and the memory is not touched (no bounds
    /// check, no race record).
    MaskedStore {
        /// Where to write when the mask holds.
        place: Place,
        /// The value (the buffer's element type).
        value: ScalarExpr,
        /// The predicate: any scalar type, tested `!= 0`.
        mask: ScalarExpr,
    },
    /// Branch on `cond != 0`.
    If {
        /// Condition, any scalar type.
        cond: ScalarExpr,
        /// Taken when non-zero.
        then: Block,
        /// Taken otherwise.
        els: Block,
    },
    /// A counted loop: `local` takes `start, start+step, ...` while below `end` (above, for a
    /// negative step). The three bounds are evaluated once, before the first iteration.
    For {
        /// The counter's local id, declared by this statement.
        local: u32,
        /// First value.
        start: ScalarExpr,
        /// Exclusive limit.
        end: ScalarExpr,
        /// Increment; zero traps.
        step: ScalarExpr,
        /// A non-semantic unroll hint (`#pragma unroll`, `[unroll]`; ROADMAP U18). Every value gives the same result; an
        /// emitter may ignore it.
        #[serde(default)]
        unroll: Unroll,
        /// Loop body.
        body: Block,
    },
    /// Loop while `cond != 0`.
    While {
        /// Condition, re-evaluated each pass.
        cond: ScalarExpr,
        /// Loop body.
        body: Block,
    },
    /// Leave the innermost loop.
    Break,
    /// Start the innermost loop's next pass.
    Continue,
    /// Leave the kernel.
    Return,
    /// Wait until every thread of `scope` (`Subgroup` or `Block`) reaches this statement. Must not
    /// sit under thread-divergent control (`KernelError::BarrierDivergent`).
    Barrier {
        /// The group that synchronizes.
        scope: Scope,
        /// Which barrier (`Subgroup`, `Block` and, since 0.42.13, `Device`, which synchronizes the whole grid with every block
        /// resident; since 0.42.18 `Cluster`, in a launch that names cluster dimensions). Only [`BarrierKind::Full`] exists; the field is here so a named or a
        /// split arrive/wait barrier is an additive variant of the kind, not another break of `Stmt`
        /// (`docs/options-u4-sync-and-atomics.md`, option B).
        kind: BarrierKind,
    },
    /// An atomic read-modify-write of one element of a global buffer: `*place = *place (op) value`
    /// as one indivisible step (**relaxed**: it orders nothing else, and a [`Stmt::Barrier`] is the
    /// only ordering a kernel has). With `old` set, the value the element held just before this
    /// thread's step is stored in that local (a fetch-op); which value that is depends on the order
    /// the threads reach the element, which the IR does not specify (section 5a). Two atomics on one
    /// element never race, whatever threads or blocks issue them; an atomic and a plain access to one
    /// element do, unless a barrier orders them (`docs/ir-kernel-layer.md`, "Atomics"). v1: a global
    /// buffer (`ReadWrite`) place or a `Shared` allocation element, an integer element type (the
    /// result wraps at the element width) or an `F16`/`Bf16`/`F32`/`F64` `Add`, `Max`, `Min` or `Exchange` (accumulation order
    /// unspecified, so a float sum is defined only inside a band: section 5a; see [`AtomicOp::Max`] for `Max`/`Min`). `order` must be
    /// any [`MemoryOrder`] (since 0.42.7 a release-class atomic and an acquire-class one on one element order the
    /// plain accesses around them in the oracle; `SeqCst` is treated as `AcqRel`) and `scope` `Subgroup`, `Block` or
    /// `Device`, or `Cluster` in a launch that names cluster dimensions (`Thread` is a typed refusal).
    AtomicRmw {
        /// The combine.
        op: AtomicOp,
        /// The element updated.
        place: Place,
        /// The operand: the buffer's element type, or for an `F16`/`Bf16` `Add` a two-lane pair of it added to the two
        /// elements from `place` in one step (ROADMAP U12b).
        value: ScalarExpr,
        /// The local that receives the old value, if the kernel wants it.
        old: Option<u32>,
        /// The memory order.
        order: MemoryOrder,
        /// The scope the atomicity holds at: `Subgroup`, `Block`, `Device`, or `Cluster` in a launch that names cluster dimensions.
        scope: Scope,
    },
    /// A [`Stmt::AtomicRmw`] with an L2 cache policy the program supplies (`.L2::cache_hint`; see [`L2Hint`]): a hint, never
    /// a meaning. Every field is as `AtomicRmw`'s. The place is a buffer element (never a `Shared` or multicast one), `order` is
    /// `Relaxed`, `Acquire`, `Release` or `AcqRel` (a form that returns no old value takes `Relaxed` or `Release`). **NVIDIA only:**
    /// only an NVIDIA emitter lowers it; the interpreter and every other emitter refuse it by name. Nothing in the crate computes
    /// the priority.
    AtomicRmwL2 {
        /// The combine.
        op: AtomicOp,
        /// The element updated: a buffer element.
        place: Place,
        /// The operand, as for [`Stmt::AtomicRmw`].
        value: ScalarExpr,
        /// The local that receives the old value, if the kernel wants it.
        old: Option<u32>,
        /// The memory order.
        order: MemoryOrder,
        /// The scope the atomicity holds at.
        scope: Scope,
        /// The L2 eviction priority.
        l2: L2Hint,
    },
    /// Compare-and-exchange: if the element equals `expected`, set it to `desired`; `old` receives the
    /// value found either way. Checked (an integer element, `expected` and `desired` of its type) and run by the
    /// oracle and `unpopped-cpu-c` (`docs/options-u4-sync-and-atomics.md`, S3).
    AtomicCas {
        /// The element.
        place: Place,
        /// The value it is compared with.
        expected: ScalarExpr,
        /// The value stored on a match.
        desired: ScalarExpr,
        /// The local that receives the value found.
        old: Option<u32>,
        /// The memory order.
        order: MemoryOrder,
        /// The scope the atomicity holds at.
        scope: Scope,
    },
    /// Compare-and-exchange that **may fail spuriously** (C++ `compare_exchange_weak`): as [`Stmt::AtomicCas`], except
    /// that it may leave an element equal to `expected` unchanged. `old` then equals `expected`, so it cannot tell the two
    /// apart: `stored` receives whether `desired` was written. `order` is the order when it stores and `failure` the
    /// order of the load when it does not (a mismatch or a spurious failure), as C++ `compare_exchange_weak`'s two orders:
    /// `failure` is `Relaxed`, `Acquire` or `SeqCst` (a failed exchange stores nothing, so it cannot release). The
    /// reference interpreter fails each thread's first execution of each such statement that would have stored.
    /// `unpopped-cpu-c` declines it: it spells no `Bool` local.
    AtomicCasWeak {
        /// The element.
        place: Place,
        /// The value it is compared with.
        expected: ScalarExpr,
        /// The value stored on a match.
        desired: ScalarExpr,
        /// The local that receives the value found.
        old: Option<u32>,
        /// The `Bool` local that receives whether `desired` was stored.
        stored: u32,
        /// The memory order when it stores.
        order: MemoryOrder,
        /// The memory order of the load when it does not store: `Relaxed`, `Acquire` or `SeqCst`.
        failure: MemoryOrder,
        /// The scope the atomicity holds at.
        scope: Scope,
    },
    /// Declare `local` as the **reduction over every device's copy** of the element a [`Place::Multicast`] names (PTX
    /// `multimem.ld_reduce`, ROADMAP U12 slice 4; the one `Stmt` U12 adds, so a breaking change). `op` combines the
    /// devices' values: `Add`, `Min` or `Max` on `I32`/`U32` (exact; `Add` wraps), `Add` on `F32`, and `Add`, `Min`
    /// or `Max` on `F16`/`Bf16`, whose sum is accumulated in `f32` and rounded to the element type once. A float `Add`
    /// has unspecified order across devices (a band, as a float atomic's; the oracle adds in device order); a NaN
    /// operand of a float `Min`/`Max` is unspecified. `order` is `Relaxed` or `Acquire` (the hardware's `weak` form is
    /// `Relaxed`); the access is at `System` scope. Each device's copy is read as an atomic access, so the read races
    /// only with a plain write, and `Acquire` takes in what a `System`-scope release (a `multimem.red`, an atomic or a
    /// barrier) published. The place must be a [`Place::Multicast`], in a launch of several devices, on a buffer the
    /// kernel can read; `local` has the element's type.
    MulticastLoadReduce {
        /// The local id.
        local: u32,
        /// The element on every device; a [`Place::Multicast`].
        place: Place,
        /// The combine.
        op: AtomicOp,
        /// The memory order: `Relaxed` or `Acquire`.
        order: MemoryOrder,
    },
    /// `griddepcontrol.wait` (programmatic dependent launch, ROADMAP U17): block this thread until every prerequisite
    /// grid of the launch has completed and its memory writes are visible. With no prerequisite grid (one launch, which
    /// is all `run_launch` and the serial C see) it does nothing; `oracle::kernel_pdl` runs two and checks the order. Which grids are prerequisites is a launch-time
    /// property of the host API (a stream attribute or a graph edge), not of the kernel, so the IR does not carry it.
    GridDepWait,
    /// `griddepcontrol.launch_dependents`: tell the hardware that the grids that depend on this one may begin to launch
    /// once every block of this grid has executed it or exited. It is a scheduling hint: it orders nothing, and a
    /// dependent still [`Stmt::GridDepWait`]s before it reads this grid's results. The oracles and the serial C ignore it.
    GridDepLaunchDependents,
    /// A device trap (PTX `trap`, a failed `device_assert`; ROADMAP U48(c)): the launch ends in failure in every thread, and
    /// nothing is promised about the memory it leaves. The oracle stops with `KernelTrap::DeviceTrap`; the serial C returns
    /// status `3`. An assert is `If { cond, then: [], els: [Print, Trap] }`.
    Trap,
    /// Device print (`printf`, `tl.device_print`; ROADMAP U48(d)). The parts are literal text and scalar values; how a value
    /// is formatted belongs to the emitter. It orders nothing, and records from different threads come in no specified
    /// order. `oracle::capture_prints` collects them.
    Print {
        /// The parts, in order.
        parts: Vec<PrintPart>,
    },
    /// A timed pause (`__nanosleep`; ROADMAP U48(b)): the thread that executes it asks to wait about `nanos` nanoseconds.
    /// `nanos` is an unsigned integer. It orders nothing and promises no duration, so no result may depend on it; an
    /// emitter with no such facility may drop it. The oracle evaluates `nanos` and does not wait.
    Sleep {
        /// The requested duration in nanoseconds.
        nanos: ScalarExpr,
    },
    /// A read of a hardware counter or id register into `result` ([`HardwareCounter`] states each one's type). The value
    /// is the machine's: two reads need not agree, and nothing is ordered by one. `result` is declared by the statement.
    ///
    /// **NVIDIA only:** only an NVIDIA emitter lowers it. The reference interpreter and every other emitter refuse it by
    /// name, with no emulation.
    ReadCounter {
        /// Which register.
        counter: HardwareCounter,
        /// The local that receives the value.
        result: u32,
    },
    /// A **register budget per warpgroup** inside the block (PTX `setmaxnreg`; CUTLASS `warpgroup_reg_alloc` /
    /// `warpgroup_reg_dealloc`): after it, each thread of warpgroup `w` may use `regs_per_thread[w]` registers. The registers
    /// move between the warpgroups of **this block only**; nothing is taken from or given to another block. It cannot fail
    /// and has no fallback path: the caller states counts whose sum over all threads fits what the block was launched with,
    /// which `check_kernel` cannot know (it is the emitter's `max_regs`).
    ///
    /// All threads of the block execute it together, in uniform control. The launch is whole warpgroups (32-lane subgroups,
    /// a block `[x, 1, 1]` with `x` a multiple of 128), there is one count per warpgroup, and each count is a multiple of 8
    /// from 24 to 256.
    ///
    /// It changes no value and orders nothing, so the oracle and `unpopped-cpu-c` ignore it; an emitter MAY ignore it too
    /// and keep one static allocation.
    RegisterBudget {
        /// Registers per thread, indexed by warpgroup.
        regs_per_thread: Vec<u32>,
    },
    /// This block's **stream-K share** of `tiles` output tiles of `iters_per_tile` contracted-axis steps each. The steps of
    /// all the tiles, laid end to end (step `s` is step `s % iters_per_tile` of tile `s / iters_per_tile`), are cut into one
    /// contiguous run per block of the grid; `first` and `count` receive where this block's run starts and how long it is.
    /// The runs cover every step once, and the emitter chooses how a remainder is spread. A run may begin or end inside a
    /// tile; combining the partial results is the kernel's own work. The operands are `U32` (their product must fit one),
    /// and `first` and `count` are `U32` locals declared by the statement.
    ///
    /// **NVIDIA only:** only an NVIDIA emitter lowers it. The reference interpreter and every other emitter refuse it by
    /// name.
    StreamKShare {
        /// How many output tiles the launch computes.
        tiles: ScalarExpr,
        /// Contracted-axis steps per tile.
        iters_per_tile: ScalarExpr,
        /// The local that receives the first step of this block's run.
        first: u32,
        /// The local that receives the length of the run.
        count: u32,
    },
    /// A **work request** (cluster launch control, PTX `clusterlaunchcontrol.try_cancel`): the block asks to take over a
    /// block of this launch that has not started. If granted, `granted` is 1, that block never runs and `block` receives its
    /// x, y and z index; otherwise `granted` is 0 and `block` is unspecified. All four are `U32` locals declared by the
    /// statement, the same in every thread of the block. All threads of the block execute it together, in uniform control.
    ///
    /// **With clusters** (`LaunchShape::cluster` of more than one block) what is taken over is a whole cluster, and all
    /// blocks of the asking cluster execute the statement together, in control that does not depend on the block index.
    /// `granted` is the same in all of them. Each receives in `block` the index of the block of the taken cluster that
    /// sits where it sits in its own (the same `ExecId::ClusterCtaId`). On NVIDIA this is the cluster-multicast form of
    /// `try_cancel`, asked by one thread of the cluster.
    ///
    /// **NVIDIA only**, as [`Stmt::StreamKShare`].
    WorkRequest {
        /// The local that receives 1 when granted, else 0.
        granted: u32,
        /// The locals that receive the index of the block taken over.
        block: [u32; 3],
    },
    /// Move registers between this block and a **pool shared by the blocks of the grid**, so that blocks with different
    /// roles hold different amounts. All threads of the block execute it together, in uniform control (blocks may differ
    /// from each other). The count is per thread, a multiple of 8 from 8 to 232. It changes no value except the one a
    /// [`GridRegisterOp::Take`] reports. The pool inside one block is [`Stmt::RegisterBudget`].
    ///
    /// **NVIDIA only**, as [`Stmt::StreamKShare`].
    GridRegisters {
        /// Take or give.
        op: GridRegisterOp,
        /// Registers per thread moved.
        regs_per_thread: u32,
    },
    /// `tl.assume(cond)` (ROADMAP U50, PM ruling Q10 A): a **value fact**. Each thread that reaches it states that `cond` holds (taken as
    /// an `If` condition is: a nonzero value, a NaN counts as true, `-0.0` as false); a thread for which it does not has undefined
    /// behaviour on a device. The oracle makes that **testable**: a false `cond` is `KernelTrap::AssumptionViolated`, so a front end that
    /// lowers `tl.assume`, `multiple_of(x, n)` (`assume x % n == 0`) or a range fact gets a kernel whose facts are checked on every
    /// oracle run. It reads no memory and writes none, orders nothing and defines no local, so it is uniform-safe at any depth; an
    /// emitter MAY use it as an optimisation hint (`__builtin_assume`, `llvm.assume`) and MUST NOT rely on it for anything else
    /// (`unpopped-cpu-c` ignores it). `max_contiguous` / `max_constancy` relate the values of several lanes, which a per-thread
    /// condition cannot state: ROADMAP U50b.
    Assume {
        /// The fact, any scalar expression `check_kernel` accepts as an `If` condition.
        cond: ScalarExpr,
    },
    /// A fact that relates the values of **several lanes** of one subgroup (ROADMAP U50b, `docs/design-lane-facts.md`):
    /// within each aligned run of `group` lanes, `value` is [`LaneRelation::Contiguous`] (`x(lane + 1) == x(lane) + 1`) or
    /// [`LaneRelation::Constant`] (`x(lane + 1) == x(lane)`). Every lane of the subgroup reaches it together, as for a
    /// [`Stmt::Collective`], and the oracle, which sees every lane's value at that rendezvous, traps with
    /// `KernelTrap::AssumptionViolated` when a run does not hold the relation. It returns nothing, defines no local, reads
    /// and writes no memory and orders nothing. An emitter spells the target's own annotation or ignores it, and does not use
    /// the fact to change the code it generates; `unpopped-cpu-c` ignores it. `value` is an integer.
    LaneFact {
        /// The integer value the relation is about.
        value: ScalarExpr,
        /// The length of an aligned run of lanes: a power of two of at least 2 that divides the subgroup size.
        group: u32,
        /// What holds between neighbouring lanes of a run.
        relation: LaneRelation,
    },
    /// A non-semantic **scheduling hint** (ROADMAP U55, PM Q14 A; `docs/options-u55-scheduling-hints.md`): a request to the emitter about
    /// how it orders its own instructions, never a meaning. The oracle ignores it (no memory effect, no ordering, no log entry),
    /// `check_kernel` checks only that it is well formed, it is uniform-safe at any depth and in divergent control (it has no uniformity
    /// requirement), and an emitter MAY lower it (`__builtin_amdgcn_sched_barrier(mask)`) **or ignore it**; ignoring it is always
    /// correct. It is **not a fence** and **not a barrier**: it synchronises nothing and orders no access. Nothing may rely on it
    /// (`unpopped-cpu-c` ignores it). The hint kinds are in [`ScheduleHint`], `non_exhaustive`, so a later hint is additive.
    ScheduleHint {
        /// What is hinted.
        hint: ScheduleHint,
    },
    /// A memory fence of `scope` with `order`. Since 0.42.8 the oracle runs it as the C++ fence rules do: a release
    /// fence (`Release`, `AcqRel`, `SeqCst`) before a relaxed atomic publishes what the thread knew; an acquire fence
    /// (`Acquire`, `AcqRel`, `SeqCst`) after a relaxed atomic read takes in what that read saw. `check_kernel` refuses a
    /// `Relaxed` fence and the scope `Thread`, and `Cluster` outside a launch that names cluster dimensions.
    Fence {
        /// The group the fence orders.
        scope: Scope,
        /// The order.
        order: MemoryOrder,
    },
    /// A collective over the threads of `scope`: every thread of the scope contributes `value`, and each
    /// receives its result in the local `result` (PM ruling 2026-11-02 on
    /// `docs/options-u5-collectives-and-richer-reductions.md`, P5). A statement and not an expression because it
    /// rendezvouses like a [`Stmt::Barrier`]. Since 0.42.3 the oracle runs it (full participation of a `Subgroup`
    /// or a `Block`; `unpopped::oracle::kernel_launch`), and `check_kernel` admits the v1 forms
    /// (`unpopped::kernel_check`'s collective checker); the shape came in the 0.42.0 break. Since 0.42.4
    /// `unpopped-cpu-c` emits it as a block-level construct between two thread loops. A call that reaches a
    /// collective is a barrier site, as one that reaches a `Barrier` is.
    ///
    /// The oracle and `unpopped-cpu-c` perform this statement over simulated threads (shipped since 0.43.2).
    /// Emitter authors who lower it to a hardware instruction are responsible for their own review.
    Collective {
        /// Which collective.
        kind: CollectiveKind,
        /// The value this thread contributes.
        value: ScalarExpr,
        /// The local that receives this thread's result.
        result: u32,
        /// The group that takes part: a `Subgroup`, a `Block`, or (`Reduce`, `Scan` and `Broadcast` only, in a launch
        /// that names cluster dimensions) a `Cluster`, whose lanes are ordered by the block's rank in the cluster, then
        /// by the thread's linear id in its block. A `Cluster` collective is lowered by an NVIDIA emitter only.
        scope: Scope,
    },
    /// A barrier of the lanes of one subgroup that the thread **names** (PTX `bar.warp.sync membermask`; CUDA
    /// `__syncwarp(mask)`): the executing lane waits until every lane whose bit is set in `members` has executed one with
    /// the same mask, and their memory accesses before it are visible to each other after it. Bit `i` is lane `i`. It is
    /// undefined for a lane to execute it with its own bit clear. Unlike a [`Stmt::Barrier`] it may sit under
    /// thread-dependent control: the mask says who takes part.
    ///
    /// **NVIDIA only:** only an NVIDIA emitter lowers it. The reference interpreter and every other emitter refuse it by
    /// name.
    MaskedSync {
        /// The `U32` member mask.
        members: ScalarExpr,
    },
    /// A [`Stmt::Collective`] over the lanes of one subgroup that the thread **names** in `members` (PTX
    /// `shfl.sync ... membermask`; a labeled, binary or tiled partition is such a mask). It rendezvouses as
    /// [`Stmt::MaskedSync`] does and may sit under thread-dependent control; each lane's `result` is its own.
    /// `kind` is `Shuffle`, `Reduce`, `Scan` or `Broadcast`. A reduction and a scan fold the members only, a scan in
    /// ascending lane order. Lane operands (`Shuffle`, `Broadcast`) are numbered over the whole subgroup, not over the
    /// members, and reading from a lane that is not a member is undefined.
    ///
    /// **NVIDIA only**, as [`Stmt::MaskedSync`].
    MaskedCollective {
        /// Which collective.
        kind: CollectiveKind,
        /// The value this lane contributes.
        value: ScalarExpr,
        /// The local that receives this lane's result.
        result: u32,
        /// The `U32` member mask.
        members: ScalarExpr,
    },
    /// A combining collective over a **tuple** state (ROADMAP R5.7 D4b, `docs/options-d4b-tuple-state-combine.md`,
    /// option B): Triton's `tl.reduce` and `tl.associative_scan` over a tuple, such as `(value, index)` for an argmax
    /// or `(mean, m2, count)` for Welford. Every thread of `scope` contributes `values` (one scalar per state
    /// component, each its own type) and receives the folded state in the locals `results`, one per component. `kind`
    /// is [`CollectiveKind::ReduceWith`] or [`CollectiveKind::ScanWith`], and its `combine` names a module function of
    /// `2k` scalar parameters (`a0..a(k-1)` then `b0..b(k-1)`, the component types twice) that returns `k` values (its
    /// [`KernelFn::result`] then [`KernelFn::results`]), with no barrier. As for the scalar form the author asserts
    /// associativity, the oracle folds left to right in lane order, a float component is compared within a tolerance
    /// and there is no exclusive scan. A rendezvous like [`Stmt::Collective`], and a barrier site.
    CollectiveTuple {
        /// [`CollectiveKind::ReduceWith`] or [`CollectiveKind::ScanWith`].
        kind: CollectiveKind,
        /// The state components this thread contributes.
        values: Vec<ScalarExpr>,
        /// The locals that receive this thread's state, one per component, declared by this statement.
        results: Vec<u32>,
        /// The group that takes part.
        scope: Scope,
    },
    /// **One thread reorders the lanes of a vector** (union row Mojo 53: `shuffle`, `interleave`, `rotate_bits_in_elt`'s
    /// lane forms): `results[i]` receives `values[lanes[i]]`. `values` share one scalar type and `lanes` is a constant
    /// list, so two vectors are shuffled by listing both and a rotation by `k` is `lanes[i] = (i + k) % n`. Every value is
    /// read before any result is written. It is not a collective: no other thread takes part.
    ///
    /// **The CPU C emitter refuses it by name**; the reference interpreter runs it.
    LaneShuffle {
        /// The source lanes.
        values: Vec<ScalarExpr>,
        /// For each result, the index of its source in `values`.
        lanes: Vec<u8>,
        /// The locals that receive the lanes, one per entry of `lanes`, declared by this statement.
        results: Vec<u32>,
    },
    /// A warp-level matrix multiply-accumulate (ROADMAP U7 S2): every lane of `atom`'s scope contributes its
    /// fragments and receives its share of `D = A.B + C`. The fragments are the `Private` arrays `a`, `b`, `c` and
    /// `d` (indices into [`KernelFn::allocs`]; `d` may be `c`), each `atom.values(..)` elements of the atom's type. A
    /// `B1` `a` or `b` may instead be `atom.values(..) / 32` `U32` words (the PTX `.b32` registers): word `r` holds
    /// elements `32r..32r+31`, low to high.
    /// A rendezvous like [`Stmt::Collective`]: it must be reached in uniform control by the whole group. The
    /// oracle gathers the lanes' fragments into the logical matrices through the atom's layouts, computes with
    /// exact products summed in `f64` (or exact integers, wrapping at the accumulator type) and rounded once to the
    /// accumulator type, and scatters `D` back. A device may sum in another order, so compare floats within a
    /// tolerance. It orders no memory.
    Mma {
        /// The atom: shape, types and fragment layouts.
        atom: MmaAtom,
        /// The `Private` allocation holding the A fragment.
        a: u32,
        /// The `Private` allocation holding the B fragment.
        b: u32,
        /// The `Private` allocation holding the C fragment.
        c: u32,
        /// The `Private` allocation that receives the D fragment.
        d: u32,
        /// The `Private` allocations of the atom's extra operands (2:4 metadata, block scales), in the order of
        /// [`MmaAtom::extras`]; empty for a dense, unscaled atom.
        #[serde(default)]
        extra: Vec<u32>,
    },
    /// A warp-level matrix load (`ldmatrix`; ROADMAP U8b, `docs/options-u8-copy-atoms.md` S2): `count` (1, 2 or 4) 8 x 8
    /// tiles of 16-bit elements are read from a `Shared` allocation and distributed over the 32 lanes of the warp. Lane
    /// `8 * t + r` (for `t < count`, `r < 8`) supplies, in `src`, the first of the **8 contiguous elements of row `r` of
    /// tile `t`**; the other lanes' `src` is not evaluated. Lane `l` then receives, in `dst` (a `Private` allocation of
    /// `2 * count` elements of the source's type), for each tile `t`: elements `2t` and `2t + 1` are, without `trans`,
    /// row `l / 4`, columns `2 * (l % 4)` and `2 * (l % 4) + 1` of tile `t`; with `trans`, rows `2 * (l % 4)` and
    /// `2 * (l % 4) + 1`, column `l / 4` (the tile transposed). A rendezvous like [`Stmt::Mma`]: reached in uniform
    /// control by the whole warp. The 8 elements each supplying lane names are read (and race-checked) as ordinary
    /// `Shared` loads. The lane distribution is the one PTX `ldmatrix.sync.aligned.m8n8` fixes; see the source note in
    /// `docs/options-u8-copy-atoms.md`.
    ///
    /// **8-bit elements** (`ldmatrix.m16n16.trans.b8`, `count` 1 or 2, `trans` required): lanes `16t + i` (`i < 16`) name
    /// **16 contiguous elements** each, column `i` of tile `t`; lane `l` receives 8 elements per tile (`dst` holds
    /// `8 * count`): row `l / 4`, columns `4 * (l % 4) ..+ 4`, then row `8 + l / 4`, the same columns.
    ///
    /// **4-bit signed elements** (`ldmatrix.m8n16.s8.s4`, `count` 1, 2 or 4, no `trans`): `src` is an `I4` place and `dst`
    /// holds `4 * count` `I8` elements. Lanes `8t + r` name **16 contiguous elements**, row `r` of the `8 x 16` tile `t`;
    /// lane `l` receives, per tile, row `l / 4`, columns `4 * (l % 4) ..+ 4`, sign-extended.
    MatrixLoad {
        /// How many 8 x 8 tiles: 1, 2 or 4.
        count: u32,
        /// Whether each tile is delivered transposed (`ldmatrix .trans`).
        trans: bool,
        /// The first element of this lane's row, when it supplies one: a `Place::Alloc` of a `Shared` allocation.
        src: Place,
        /// The `Private` allocation (index into [`KernelFn::allocs`]) that receives this lane's `2 * count` elements.
        dst: u32,
    },
    /// Initialise the `mbarrier` object at `bar` (U8c; PTX `mbarrier.init`): its arrival count is `count` (at least 1), its
    /// pending arrivals are `count`, its transaction count is 0 and its phase is 0. `bar` is a place of a `Shared`
    /// allocation of 64-bit elements; the oracle keeps the object's state beside the element (reading the element as data
    /// is not modelled), and the initialisation is a logged write to that element, so another thread's use needs a barrier
    /// after it, as on hardware. Not a rendezvous.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarInit {
        /// The `Shared` 64-bit element holding the object.
        bar: Place,
        /// The arrival count, at least 1.
        count: ScalarExpr,
    },
    /// Arrive at the `mbarrier` at `bar` (`mbarrier.arrive`): one pending arrival is consumed, after first adding `tx`
    /// bytes to the transaction count when given (`arrive.expect_tx`). When no arrival is pending and the transaction
    /// count is 0 the phase completes: the phase number advances and the pending arrivals return to the arrival count.
    /// A release-class atomic access at `Block` scope: what the thread wrote before it is visible to a thread whose
    /// [`Stmt::MbarWait`] later sees the phase complete. Arriving at an uninitialised barrier is
    /// `KernelTrap::MbarrierMisuse`.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarArrive {
        /// The barrier.
        bar: Place,
        /// Bytes to add to the transaction count first (`expect_tx`), when the arrival also announces a transfer.
        tx: Option<ScalarExpr>,
    },
    /// Arrive at the `mbarrier` at `bar` and leave it (`mbarrier.arrive_drop`; union row CUDA 21): this thread's arrival
    /// counts for the current phase, and the arrival count every later phase expects is one lower. The same release-class
    /// atomic access and the same traps as [`Stmt::MbarArrive`] (an arrival with none pending, an uninitialised barrier).
    /// A thread that has dropped must not arrive at the barrier again; the model does not track who dropped, only the
    /// count. It counts threads only: no transaction bytes and no copy are involved.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarArriveDrop {
        /// The barrier.
        bar: Place,
    },
    /// Subtract `bytes` from the transaction count of the `mbarrier` at `bar` (`mbarrier.complete_tx`): what an
    /// asynchronous copy does as its data lands. Completes the phase when it brings the count to 0 with no arrival
    /// pending. A release-class atomic access like [`Stmt::MbarArrive`].
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarCompleteTx {
        /// The barrier.
        bar: Place,
        /// The bytes that landed.
        bytes: ScalarExpr,
    },
    /// Add `bytes` to the transaction count of the `mbarrier` at `bar` without arriving (`mbarrier.expect_tx`): the
    /// announcement half of [`Stmt::MbarArrive`]'s `tx`. A release-class atomic access like [`Stmt::MbarArrive`]; the
    /// count reaching 0 with no arrival pending completes the phase. `unpopped-cpu-c` refuses it.
    MbarExpectTx {
        /// The barrier.
        bar: Place,
        /// How many bytes to expect.
        bytes: ScalarExpr,
    },
    /// Ask whether the phase of parity `parity` of the `mbarrier` at `bar` has completed, without blocking
    /// (`mbarrier.test_wait`): the `Bool` local `result` receives the answer. A true answer is an acquire-class access, like
    /// a finished [`Stmt::MbarWait`]; a false one orders nothing, and the oracle lets the other threads run before this
    /// one continues. `unpopped-cpu-c` refuses it.
    MbarTestWait {
        /// The barrier.
        bar: Place,
        /// The phase parity, 0 or 1.
        parity: ScalarExpr,
        /// The `Bool` local that receives whether the phase has completed.
        result: u32,
    },
    /// Make this thread's earlier `mbarrier` initialisations visible to the asynchronous operations of its cluster
    /// (`fence.mbarrier_init.release.cluster`). The oracle runs one proxy that sees an initialisation at once, so it does
    /// nothing there; an emitter for hardware spells it. `unpopped-cpu-c` refuses it.
    MbarInitFence,
    /// Invalidate the `mbarrier` object at `bar` (`mbarrier.inval`), so that its element can be used for something else or
    /// initialised again. The barrier must be initialised; every later `mbarrier` statement on it, other than
    /// [`Stmt::MbarInit`], is `KernelTrap::MbarrierMisuse` (a thread still waiting on it included). It is a logged write to
    /// the element, like the initialisation, so it must be ordered after every other thread's use. Not a rendezvous.
    /// `unpopped-cpu-c` refuses it.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarInval {
        /// The barrier.
        bar: Place,
    },
    /// An `mbarrier` operation on **other blocks of the cluster** (ROADMAP U93): `op` is applied to the barrier at the
    /// same offset as `bar` in the shared memory of each block `target` names (PTX ISA 9.5 9.7.15.16.14 to .16). The
    /// launch must name cluster dimensions.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation, so nothing it does to another block's barrier is checked here. Not modelled: `.relaxed` arrival, an
    /// arrival count other than one, `arrive_drop`.
    MbarCluster {
        /// The barrier's offset, named by this block's own: a `Place::Alloc` of a `Shared` 64-bit element.
        bar: Place,
        /// The operation.
        op: MbarClusterOp,
        /// Which blocks.
        target: MbarClusterTarget,
    },
    /// Wait until the phase of the `mbarrier` at `bar` whose parity is `parity` (0 or 1) has completed
    /// (`mbarrier.try_wait.parity` in a loop): true once the barrier's current phase number has the other parity, so
    /// `parity` 0 waits for the first phase and `parity` 1 passes at once on a fresh barrier (the previous phase of
    /// the first one is complete by convention). The thread blocks; it resumes when some other thread's arrival
    /// completes the phase, and a block in which every remaining thread waits is `KernelTrap::MbarrierDeadlock`. An
    /// acquire-class atomic access at `Block` scope. Not a rendezvous: any subset of the block's threads may wait.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    MbarWait {
        /// The barrier.
        bar: Place,
        /// Which phase parity to wait for: 0 or 1.
        parity: ScalarExpr,
    },
    /// A warp-level matrix store (`stmatrix`; ROADMAP U8b slice 2): the inverse of [`Stmt::MatrixLoad`]. Lane `l` holds
    /// in `src` (a `Private` allocation of `2 * count` 16-bit elements) the fragment it would have received from a load
    /// of the same `count` and `trans`; lane `8 * t + r` (`t < count`, `r < 8`) supplies in `dst` (a place of a
    /// `Shared` allocation of the same element type) the first of the **8 contiguous elements of row `r` of tile `t`**
    /// and **writes** them, so the elements the warp assembled land where the supplying lanes point (the other lanes'
    /// `dst` is not evaluated). The writes are ordinary logged `Shared` writes by the supplying lane, ordered by the
    /// next barrier like any other store; this statement orders no memory itself. A rendezvous like
    /// [`Stmt::MatrixLoad`], reached in uniform control by the whole warp. `stmatrix` exists from `sm_90`.
    ///
    /// **8-bit elements** (`stmatrix.m16n8.trans.b8`, `trans` required): lanes `8t + c` (`c < 8`) name **16 contiguous
    /// elements** each, column `c` of the `16 x 8` tile `t`; `src` holds `4 * count` elements per lane: for tile `t`, rows
    /// `l / 4` columns `2 * (l % 4)` and `+ 1`, then row `8 + l / 4`, the same columns.
    MatrixStore {
        /// How many 8 x 8 tiles: 1, 2 or 4.
        count: u32,
        /// Whether each tile is stored transposed (`stmatrix .trans`).
        trans: bool,
        /// The first element of this lane's row, when it supplies one: a `Place::Alloc` of a `Shared` allocation.
        dst: Place,
        /// The `Private` allocation (index into [`KernelFn::allocs`]) holding this lane's `2 * count` elements.
        src: u32,
    },
    /// Load a tile (ROADMAP T2, `docs/design-opaque-tile-mma.md`): the `rows x cols` elements of the [`MemorySpace::Tile`]
    /// allocation `d` are read from `src`: element `(r, c)` is the element at `src + (origin[0] + r) * elements_per_row +
    /// origin[1] + c`, in `src`'s allocation or buffer (`src` is a `Place::Alloc` of a `Shared` allocation or a one-index
    /// `Place::Logical`; its index names the element the offsets count from). Every element is an ordinary logged load. A
    /// tile is held by the whole subgroup and no element of it is addressable, so the statement is reached in uniform control
    /// (a divergent one is `BarrierDivergent`) and every lane of the subgroup executes it identically. The element type of
    /// `src` is the tile's. With `transpose` the tile is read from the source's other axis order: element `(r, c)` is the
    /// element at `src + (origin[0] + c) * elements_per_row + origin[1] + r`, so the source region is `cols x rows`. It is
    /// the same logged loads at different offsets; nothing is stored transposed.
    ///
    /// Every tile statement also takes a [`MemorySpace::WorkgroupTile`], with the block in the subgroup's place. For
    /// either kind the operands must be the same for every holder of the tile, and no holder may have returned
    /// (`KernelError::Tile`).
    TileLoad {
        /// The tile (index into [`KernelFn::allocs`], a [`MemorySpace::Tile`] allocation).
        d: u32,
        /// The element the offsets count from.
        src: Place,
        /// The distance in elements between two rows of the source.
        elements_per_row: ScalarExpr,
        /// The row and the column of the source the tile starts at.
        origin: [ScalarExpr; 2],
        /// Read the source with its axes swapped (see above). `false` (the default) is the plain load.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        transpose: bool,
    },
    /// `d = a * b + c` over tiles: `a` is `m x k`, `b` is `k x n`, `c` and `d` are `m x n` (`d` may be `c`). The element of
    /// `D` is the sum of `C` and the `k` products, the products exact, summed in ascending `k` and rounded **once** to the
    /// accumulator type (the contract of [`Stmt::Mma`]), so a device that sums in another order or at another width is compared
    /// within a tolerance, never by bytes. `a` and `b` have one element type and `c` and `d` another: `F32` over any float, `F64`
    /// over `F64`, `F16`/`BF16` over `F16`/`BF16`, or `S32` over `S8`/`U8`/`S4`/`U4`, where the sum is exact and wraps (no
    /// `.satfinite`). A sub-byte tile cannot be a [`Stmt::TileStore`] source.
    /// Uniform control, like [`Stmt::TileLoad`].
    TileMma {
        /// The result tile.
        d: u32,
        /// The left operand.
        a: u32,
        /// The right operand.
        b: u32,
        /// The accumulator.
        c: u32,
    },
    /// Set every element of the tile `d` to `value` (converted to the tile's element type with the rounding of an `Assign`).
    /// Uniform control.
    TileFill {
        /// The tile.
        d: u32,
        /// The value.
        value: ScalarExpr,
    },
    /// `d = alpha * x + beta * d` over tiles (CuTe `axpby`). `x` differs from `d` in nothing but its index; the element type
    /// is `F32`, `F64`, `F16` or `BF16`, and `alpha` and `beta` are of it, the same in every thread of the holder. Both tiles
    /// are read at every element (a `beta` of zero does not skip `d`), so every element of each must have been written. The
    /// element is computed in `f64` and rounded to the element type: a device that rounds each product is compared within a
    /// tolerance, never by bytes. Uniform control, like [`Stmt::TileLoad`].
    TileAxpby {
        /// The tile read and written.
        d: u32,
        /// The other tile read.
        x: u32,
        /// The factor of `x`.
        alpha: ScalarExpr,
        /// The factor of `d`.
        beta: ScalarExpr,
    },
    /// Convert the tile `a` to the layout of the tile `d` (ROADMAP U108): element `(r, c)` of `d` becomes element `(r, c)` of
    /// `a`. A tile states no layout in the IR (which lane holds which element is the target's choice, per tile), so the
    /// statement changes no value; it is where a target that holds the two tiles differently moves the elements. The two
    /// tiles have one shape, element type, bit operation and TF32 marking, and one kind of holder; every element of `a`
    /// must have been written. Uniform control, like [`Stmt::TileLoad`].
    TileConvert {
        /// The tile written.
        d: u32,
        /// The tile read.
        a: u32,
    },
    /// Write every element of the tile `d` from other tiles, or from a sequence, by their positions ([`TileShapeOp`]).
    /// The sources are read whole before `d` is written, so `d` may be one of them, and every element of a source must
    /// have been written. A source has `d`'s element type, TF32 marking, bit operation and kind of holder; the shapes
    /// are the operation's. Like [`Stmt::TileConvert`] it names no layout: which lane holds which element is the target's
    /// choice, and this statement is where the target moves them. Uniform control, like [`Stmt::TileLoad`].
    TileShape {
        /// The tile written.
        d: u32,
        /// Which elements go where.
        op: TileShapeOp,
    },
    /// Store the tile `a` to `dst`, the inverse of [`Stmt::TileLoad`]: element `(r, c)` goes to `dst + (origin[0] + r) *
    /// elements_per_row + origin[1] + c`. The subgroup's first lane performs the writes (one logged writer, as on hardware
    /// where one operation stores the tile); uniform control. Every element of the tile must have been written (by a load,
    /// a fill or an MMA). With `transpose` element `(r, c)` goes to
    /// `dst + (origin[0] + c) * elements_per_row + origin[1] + r`, so the destination region is `cols x rows`.
    TileStore {
        /// The tile.
        a: u32,
        /// The element the offsets count from.
        dst: Place,
        /// The distance in elements between two rows of the destination.
        elements_per_row: ScalarExpr,
        /// The row and the column of the destination the tile starts at.
        origin: [ScalarExpr; 2],
        /// Write the destination with its axes swapped (see above). `false` (the default) is the plain store.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        transpose: bool,
    },
    /// Declare `local` as one element of the buffer parameter that `handle` selects from `table` (a bindless read).
    ///
    /// A handle is a `U32` value, an index into `table`: it holds no address, and a kernel may keep it in a buffer or
    /// compute it. Every entry of `table` is a buffer parameter whose role reads, all of one element type and one stated
    /// rank, which `coords` matches. A handle that is not below `table.len()` traps. Unless `nonuniform` is set, the
    /// lanes of a subgroup must pass the same handle, and `check_kernel` refuses a handle it cannot show to be so.
    BindlessLoad {
        /// The local declared, of the table's element type.
        local: u32,
        /// The buffer parameters a handle can name.
        table: Vec<u32>,
        /// Which entry of `table`.
        handle: ScalarExpr,
        /// One coordinate per dimension of the selected buffer.
        coords: Vec<ScalarExpr>,
        /// The lanes of a subgroup may pass different handles.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        nonuniform: bool,
    },
    /// Store `value` to one element of the buffer parameter that `handle` selects from `table`. The handle, the table
    /// and `nonuniform` are as in [`Stmt::BindlessLoad`]; every entry's role writes.
    BindlessStore {
        /// The buffer parameters a handle can name.
        table: Vec<u32>,
        /// Which entry of `table`.
        handle: ScalarExpr,
        /// One coordinate per dimension of the selected buffer.
        coords: Vec<ScalarExpr>,
        /// The value, a scalar of the table's element type.
        value: ScalarExpr,
        /// The lanes of a subgroup may pass different handles.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        nonuniform: bool,
    },
    /// Declare `local` (`F32`) as a filtered read of a buffer parameter of rank 1 to 3 whose role is `Read`. A texel is `F32`, `F16`,
    /// `Bf16`, `I8`, `U8`, `I16` or `U16`: each widens to `F32` without rounding, so the filter's weights act on the texel's own value.
    ///
    /// `coords` are `F32`, one per dimension, in the buffer's coordinate order, in texel units: texel `i` covers
    /// `[i, i + 1)` and its centre is at `i + 0.5`. [`SampleFilter::Nearest`] reads texel `floor(c)`.
    /// [`SampleFilter::Linear`] weighs the two texels whose centres surround `c` along each dimension (four texels at
    /// rank 2, eight at rank 3). The oracle interpolates in `F32`, along the last dimension first; hardware may round or quantize the
    /// weights differently. [`SampleAddress`] says which texel an index outside the buffer names. A coordinate that is
    /// not finite traps.
    Sample {
        /// The local declared.
        local: u32,
        /// The buffer parameter.
        buffer: u32,
        /// One coordinate per dimension.
        coords: Vec<ScalarExpr>,
        /// Which texels are read and how they are combined.
        filter: SampleFilter,
        /// What an index outside the buffer names.
        address: SampleAddress,
        /// A **layered** read: an integer expression naming the layer, the buffer's first dimension. The buffer's rank is then one more
        /// than `coords` has, the layer is never filtered, and a layer outside the buffer is clamped to its first or last (the
        /// `tex1DLayered` / `tex2DLayered` of CUDA), whatever `address` says.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<ScalarExpr>,
    },
    /// A store to a surface (PTX `sust.b`, the unformatted form): `value` (one, two or four elements of the buffer's element type) is
    /// written at `coords`, which are integers, one per dimension in the buffer's coordinate order (`layer` names the layer of a layered
    /// surface, the buffer's first dimension, as for [`Stmt::Sample`]). The buffer is a parameter of rank 1 to 3 whose role is `Write` or
    /// `ReadWrite`. [`SurfaceBoundary`] says what an out-of-bounds coordinate does. **NVIDIA only:** only an NVIDIA emitter lowers it;
    /// the reference interpreter and every other emitter refuse it by name. It reads no memory.
    SurfaceStore {
        /// The buffer parameter.
        buffer: u32,
        /// One integer coordinate per dimension (not counting `layer`).
        coords: Vec<ScalarExpr>,
        /// The layer of a layered surface.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layer: Option<ScalarExpr>,
        /// The elements written: one, two or four.
        value: Vec<ScalarExpr>,
        /// What an out-of-bounds coordinate does.
        boundary: SurfaceBoundary,
    },
    /// An asynchronous release operation on a global buffer element: a store of one, two or four values
    /// ([`ReleaseAsyncKind::Store`]), or an add of one value ([`ReleaseAsyncKind::Add`]), with release ordering at `scope`
    /// (`Device` or `System`) and no `mbarrier` to complete on. ROADMAP U92. The place is a buffer element
    /// ([`Place::Logical`]) of a `Write` or `ReadWrite` buffer (`ReadWrite` for the add). A store of two values takes a 32 or
    /// 64-bit element and of four values a 32-bit element; the add takes `U32`, `I32`, `U64` or `I64`. **NVIDIA only:** only an
    /// NVIDIA emitter lowers it; the reference interpreter and every other emitter refuse it by name.
    ReleaseAsyncGlobal {
        /// What it does.
        kind: ReleaseAsyncKind,
        /// The first element written: a buffer element.
        place: Place,
        /// The values, of the buffer's element type: one, two or four for a store, one for an add.
        value: Vec<ScalarExpr>,
        /// The scope the release holds at: `Device` or `System`.
        scope: Scope,
    },
    /// Declare `local` (`U32`) as the size of an image: the texel count along one dimension, or the number of levels (see
    /// [`ImageQueryKind`]). The image is a buffer parameter of rank 1 or more whose role is `Read` or `ReadWrite`. The value
    /// is the same for every thread of a launch. It reads no texel; it has no other query forms.
    ImageQuery {
        /// The local declared.
        local: u32,
        /// The buffer parameter.
        buffer: u32,
        /// What is asked.
        query: ImageQueryKind,
    },
    /// A matrix-vector product by one thread: `out[i] = bias[i] + sum_j matrix[i * cols + j] * input[j]` for `i < rows`
    /// and `j < cols` (no `bias` adds nothing). Each place names the **first** element of a run of consecutive elements:
    /// an allocation element or a rank-1 buffer element; the matrix is row-major. `matrix` and `input` are each `F32`,
    /// `F16`, `Bf16` or an FP8 (`Fp8E4M3FN`, `Fp8E5M2`) element, with `out` and `bias` `F32`; or each `I8` or `U8`, with
    /// `out` and `bias` `I32`. The two need not be the same element. An emitter reads the elements from the places and
    /// declines a pair it cannot spell. Everything is read before `out` is written. For the floating-point elements the
    /// oracle widens each factor exactly to `F32` and adds the terms in `j` order, rounding each product and each sum; a
    /// hardware unit may order or round them differently. The integer sum is exact, then wraps to `I32`.
    MatVec {
        /// The first of `rows` results.
        out: Place,
        /// The first of `rows * cols` matrix elements.
        matrix: Place,
        /// The first of `cols` vector elements.
        input: Place,
        /// The first of `rows` addends, if any.
        bias: Option<Place>,
        /// 1 to 1024.
        rows: u32,
        /// 1 to 1024.
        cols: u32,
    },
    /// Accumulate an outer product into a matrix by one thread: `matrix[i * cols + j] += row[i] * col[j]`. Places and
    /// shape are as on [`Stmt::MatVec`]; `row` and `col` take the elements `matrix` and `input` take there, and `matrix`
    /// is `F32` or `I32` as `out` is there. `matrix` is a `ReadWrite` buffer or `Shared` run. Each element's addition is a
    /// `Relaxed` `Device`-scope atomic add, so threads may accumulate into one matrix; the elements are not updated
    /// together, and the order of the additions is unspecified. Both vectors are read before the first addition.
    OuterAccumulate {
        /// The first of `rows * cols` accumulator elements.
        matrix: Place,
        /// The first of `rows` elements.
        row: Place,
        /// The first of `cols` elements.
        col: Place,
        /// 1 to 1024.
        rows: u32,
        /// 1 to 1024.
        cols: u32,
    },
    /// `fence.proxy.async.shared::cta` (ROADMAP U8c, slice 0): order this thread's earlier **generic-proxy** writes to
    /// `Shared` memory before later **async-proxy** reads of the same memory by [`Stmt::Wgmma`], [`Stmt::Tcgen05Mma`]
    /// and the like. PTX ISA 9.5: "Accessing the same memory location across multiple proxies needs a cross-proxy
    /// fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the
    /// async proxy" (9.7.17.4, 9.7.10.28.2), and for `wgmma` "An async proxy fence must be used to establish an
    /// ordering between prior writes to shared memory matrices and subsequent reads of the same matrices in a
    /// wgmma.mma_async instruction" (9.7.17.7.1). The fence "take\[s\] effect within a single thread and therefore do\[es\]
    /// not have a .scope qualifier": it covers the writes **this thread** made, and its effect composes with a barrier
    /// as the memory model says (so a thread that reads another thread's stores still needs the barrier, and that
    /// writer needs its own `ProxyFence`). The completion of an asynchronous-proxy operation (`CopyBulk`, a `wgmma`)
    /// is followed by an implicit fence the other way (9.7.17.4), so the bytes a `CopyBulk` wrote need none. The
    /// oracle traps a missing fence: [`KernelTrap::MissingProxyFence`](crate::oracle::kernel_eval::KernelTrap).
    /// `check_kernel` admits `Shared` and `Global` (`.async.global`, ROADMAP U51; the `.shared::cluster` form is not modelled). Over
    /// `Global` the fence orders this thread's generic-proxy stores to global buffers before an async-proxy read of them (the source
    /// of a `CopyBulk` or `CopyUnpack`); PTX ISA 9.5, 8.7 "morally strong operations ... performed via the same proxy" makes the
    /// unfenced pair a data race, 9.7.10.28.2 and 9.7.15.4 give the fence, and the oracle traps `MissingProxyFenceGlobal`. A bare
    /// `fence.proxy.async` (every space) is a `ProxyFence` of each space in turn. The opposite
    /// hazard (ROADMAP U51): a generic `Store` to a `Shared` element a `Wgmma` has read and no `WgmmaWait` has yet completed is
    /// `KernelTrap::WriteToInFlightAsyncRead` (PTX ISA 9.5, 9.7.17.4: the completion carries the implicit fence, 8.7.1: a conflict
    /// not ordered is a data race). The same holds for a tile a `Tcgen05Mma`
    /// reads, until the `Tcgen05Commit` of the thread that issued it (9.7.18: the commit makes the mbarrier track the completion of the
    /// prior operations). The **completion** of either read (the
    /// `WgmmaWait` or the `Tcgen05Commit`) is also a read by that thread for the race detector, so a write that is not ordered after the
    /// completion is a `DataRace` even when nothing is in flight any more (the happens-before half). Not modelled: an atomic as the
    /// generic-proxy write. A global element a `CopyBulk` or `CopyUnpack` reads is in flight too, until a thread of the issuing
    /// block completes an `MbarWait` covering the copy: a `Store` before that is `KernelTrap::WriteToInFlightAsyncReadGlobal`
    /// (`docs/options-u51-deferred-bulk-read.md`; a raw source names no element and is not marked).
    ProxyFence {
        /// The state space the fence orders: `Shared` only.
        space: MemorySpace,
    },
    /// One side of a one-directional proxy fence between the generic and async proxies at cluster scope (PTX ISA
    /// 9.7.15.4). With `acquire` false it is the **release**,
    /// `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster`; with `acquire` true the **acquire**,
    /// `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster`. It needs a launch with cluster
    /// dimensions. **Only an NVIDIA emitter lowers it**: the interpreter and `unpopped-cpu-c` refuse it by name.
    ClusterProxyFence {
        /// The acquire side rather than the release side.
        acquire: bool,
    },
    /// A warpgroup-level asynchronous matrix multiply-accumulate (`wgmma.mma_async.m64nNk16`; ROADMAP U7 S4, **option
    /// A: no swizzle and no descriptor bits are modelled, and there was no ISA text to check them against**). The 128
    /// threads of a warpgroup (a block of `Scope::Warpgroup` groups, 32-lane subgroups, a launch block `[x, 1, 1]` with
    /// `x` a multiple of 128) issue it together, in uniform control: `D = A.B + C` for a 64 x 16 `A` at `a` (row-major,
    /// K-major) and an `n` x 16 `B` at `b` (row-major, K-major), both places of `Shared` allocations of `ab` (16-bit
    /// float) elements, with `D` the thread's `Private` fragment `d` of `n / 2` `acc` elements in the `wgmma` layout
    /// (see `oracle/kernel_wgmma.rs`). `scale_d` zero overwrites `D` instead of accumulating into it. The operand
    /// tiles are read when the statement executes (ordinary logged `Shared` reads, so they must be ordered after the
    /// stores that fill them); the result **lands at the [`Stmt::WgmmaWait`] that covers the group a
    /// [`Stmt::WgmmaCommit`] closed**, and an operation never committed is never waited for. Reading `d` before then
    /// returns its old value and is **not** trapped. The input and accumulator types are on `ab` and `acc` below. A sparse
    /// `A` is [`Stmt::WgmmaSparse`], which wraps this statement. Register accesses are ordered by [`Stmt::WgmmaFence`].
    Wgmma {
        /// Columns of `B` and `D`: a multiple of 8, 8 to 256.
        n: u32,
        /// The input element type: `F16`, `Bf16`, an 8-bit float (`Fp8E4M3FN`, `Fp8E5M2`) for `A` and `B` alike, `I8` or
        /// `U8` (`b_ty` may give `B` the other signedness), `B1` meaning **`.b1` with `.and.popc`** (`m64nNk256`: `K` is 256
        /// one-bit elements per row-major tile row, the accumulator `I32` counts the positions where `A` and `B` are both
        /// 1; `n` a multiple of 8; row-major tiles only, `A` not in registers, no `b_ty`, no `satfinite`; NVIDIA only, and
        /// no emitter lowers it yet), or `F32` meaning **`.tf32`**. The integers are
        /// `m64nNk32` with the 8-bit tile and fragment shapes below, and `n` is 8, 16, 24, 32 or a multiple of 16 up to 224. 8-bit (**`m64nNk32`**): `K` is 32, so a row-major tile has 32 elements per row and a
        /// `Canonical` layout's core-matrix row is 16; an `a_regs` fragment is 16 values, element `i` of lane `l` of warp
        /// `w` at row `16 w + l / 4 + 8 * ((i / 4) % 2)`, column `4 * (l % 4) + i % 4 + 16 * (i / 8)`. `e4m3` and `e5m2` may be mixed through `b_ty`. `tf32` (**`m64nNk8`**): `K` is 8, a
        /// `Canonical` core-matrix row is 4, each element is rounded to tf32 before its product (`cvt.rna.tf32.f32`), and
        /// an `a_regs` fragment is 4 values, element `i` of lane `l` of warp `w` at row `16 w + l / 4 + 8 * (i % 2)`,
        /// column `l % 4 + 4 * (i / 2)`. Neither has an MN-major layout (the PTX syntax has no `imm-trans`).
        #[serde(with = "crate::text::ek")]
        ab: ElementKind,
        /// The accumulator element type: `F32`; also `F16` for `F16` and 8-bit float inputs (K-major operands); `I32` for the integer inputs
        /// (it wraps unless `satfinite`). The oracle sums exactly and rounds once to this type; the ISA leaves
        /// accumulation order and rounding unspecified.
        #[serde(with = "crate::text::ek")]
        acc: ElementKind,
        /// The first element of the `A` tile: a `Place::Alloc` of a `Shared` allocation.
        a: Place,
        /// The first element of the `B` tile: a `Place::Alloc` of a `Shared` allocation.
        b: Place,
        /// The `Private` allocation (index into [`KernelFn::allocs`]) holding this thread's `D` fragment.
        d: u32,
        /// Zero: `D = A.B`; nonzero: `D = A.B + D`. An integer expression.
        scale_d: ScalarExpr,
        /// How the `A` tile sits in its allocation (default `RowMajor`, the meaning before this field).
        #[serde(default)]
        a_layout: OperandLayout,
        /// How the `B` tile sits in its allocation (default `RowMajor`).
        #[serde(default)]
        b_layout: OperandLayout,
        /// `A` from **registers** (`wgmma.mma_async` with `A` in registers; PTX ISA 9.5 9.7.17.5.1.2, Figure 151): the
        /// `Private` allocation (index into [`KernelFn::allocs`]) holding this thread's fragment of `A`, 8 elements of
        /// `ab` `a0 .. a7` ("four .f16x2 registers"). Element `i` of the thread `l` of warp `w` is row
        /// `16 w + l / 4 + 8 * ((i / 2) % 2)`, column `2 * (l % 4) + i % 2 + 8 * (i / 4)` of the 64 x 16 `A`. When
        /// `Some`, `a` and `a_layout` are not read (give `a` as the fragment's own `Place::Alloc`, index 0) and a layout
        /// on `A` is refused by the checker. The fragment is read when the statement executes. Register-`A` has no
        /// transposed form (the ISA's register-`A` syntax has only `imm-trans-b`). The fragment needs a
        /// [`Stmt::WgmmaFence`] after this thread's last access to it, as the accumulator does.
        #[serde(default)]
        a_regs: Option<u32>,
        /// The element type of `B` when it differs from `ab`: `None` (the default) means `ab`. PTX ISA 9.5 9.7.17.5.2
        /// allows `A` and `B` to differ only for `.s8`/`.u8` (one signed, one unsigned) and for `.e4m3`/`.e5m2`.
        #[serde(default, with = "crate::text::ek_opt")]
        b_ty: Option<ElementKind>,
        /// `.satfinite` (integer inputs only): the accumulated value is limited to the `i32` range instead of wrapping.
        /// The ISA leaves the accumulation order unspecified; the oracle forms the exact sum and limits it once.
        #[serde(default)]
        satfinite: bool,
    },
    /// `wgmma.fence.sync.aligned` (PTX ISA 9.5 9.7.17.7.1): order this thread's earlier accesses to the registers a
    /// [`Stmt::Wgmma`] uses (the `D` fragment and an `A` fragment, here `Private` allocations) before it. The oracle traps
    /// `KernelTrap::MissingWgmmaFence` for a `Wgmma` with no fence before it in the thread, with a load or store of `d`
    /// or `a_regs` since the last fence, or whose fragment an earlier unfenced `Wgmma` used with another shape or as its
    /// `D` where this one reads it as `A`. The `.sync` wait of the warp is not modelled (the `Wgmma` itself is a
    /// rendezvous).
    WgmmaFence,
    /// Close this thread's open [`Stmt::Wgmma`] operations into one group (`wgmma.commit_group`). A commit with no
    /// open operation still makes a group, so that wait counts line up.
    WgmmaCommit,
    /// Wait until at most `pending` of this thread's committed [`Stmt::Wgmma`] groups are still in flight
    /// (`wgmma.wait_group`); the older ones land in their `d` fragments.
    ///
    /// The oracle lands the results here and does not block, and no fence is modelled.
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    WgmmaWait {
        /// How many of the newest groups may stay in flight.
        pending: u32,
    },
    /// One thread issues a `tcgen05.mma`: `D = A.B + scale_d * D`, a 128 x 16 `A` tile times an `n x 16` `B` tile (both
    /// K-major, row-major, in `Shared` allocations of the 16-bit float type `ab`), into the `128 x n` block of the
    /// **tensor-memory** allocation `d` (`MemorySpace::Tensor`) starting at column `d_col`: row `m` of `D` is lane `m`.
    /// Products are exact in `f64`, summed in ascending `k` from the old `D` (or from zero when `scale_d` is 0) and
    /// rounded once to `F32`, as for [`Stmt::Mma`]. The oracle reads the tiles and writes `D` at issue as logged accesses
    /// by the issuing thread, so a thread that reads `D` without an acquire that follows a [`Stmt::Tcgen05Commit`] is a
    /// `DataRace`. **Not modelled, and so not to be counted as covered:** instruction and shared-memory descriptors and
    /// swizzle modes (no ISA text was read), `tcgen05.alloc`/`dealloc` (the allocation is static), tensor-memory `A`,
    /// `cta_group::2` pairs, transposed operands, sparse kinds, the block-scaled forms that [`Tcgen05BlockScale`] lists as not built,
    /// half-precision accumulate,
    /// `tcgen05.st`, and ordering of an in-flight product against a later product.
    Tcgen05Mma {
        /// Columns of `B` and `D`: a multiple of 8, 8 to 256.
        n: u32,
        /// The input element type: `F16`, `Bf16`, an 8-bit float or FP4 (see `b_ty`), `I8` or `U8` (**`.kind::i8`**: `K` is
        /// 32, `B` may differ in signedness through `b_ty`, `acc` is `I32` over `I32` tensor memory and wraps, no negation or
        /// MN-major layout, and `n` above 32 steps by 16), `S1Z4M11` (**`.kind::ti16`**: `K` is 16, `A` and `B` are both `S1Z4M11`,
        /// `acc` is `I32` over `I32` tensor memory and wraps, no negation or MN-major layout, `n` steps by 8 at `m` 64 and by 16 at
        /// `m` 128), or `F32` meaning **`.kind::tf32`**
        /// (`K` is 8, each element rounded to tf32 before its product, `A` and `B` alike, `acc` `F32`, no MN-major layout:
        /// PTX allows transposed tf32 only under a swizzle that is not modelled).
        #[serde(with = "crate::text::ek")]
        ab: ElementKind,
        /// The accumulator element type (`dtype`, instruction-descriptor bits 4-5; `F16 = 0` and `F32 = 1` for `.kind::f16` and
        /// `.kind::f8f6f4`, PTX ISA 9.5 Tables 52-53; CUTLASS `CFormat` agrees): `F32`, or `F16`. With `F16`, "the
        /// sub-word elements of matrix D are expected not to be packed within a 32-bit Tensor Memory word ... a Tensor
        /// Memory word would contain a single 16-bit element in its lower 16 bits" (PTX 9.7.18.10.5): the `Tensor`
        /// allocation is `U32` (words), the oracle writes the binary16 bits into the low 16 bits and **zero** into the upper
        /// 16 (PTX does not say what they hold: a kernel must not read them). The sum is rounded to binary16 once, from the
        /// exact `f64` sum plus the old `D` (PTX does not say how an `F16` accumulator rounds inside the instruction: this is
        /// the oracle's contract, not a measurement of hardware).
        #[serde(with = "crate::text::ek")]
        acc: ElementKind,
        /// The first element of the `A` tile: a `Place::Alloc` of a `Shared` allocation.
        a: Place,
        /// The first element of the `B` tile: a `Place::Alloc` of a `Shared` allocation.
        b: Place,
        /// The `Tensor` allocation (index into [`KernelFn::allocs`]) holding `D`.
        d: u32,
        /// The first column of `D` in tensor memory. An integer expression.
        d_col: ScalarExpr,
        /// Zero: `D = A.B`; nonzero: `D = A.B + D`. An integer expression.
        scale_d: ScalarExpr,
        /// How the `m`-row `A` tile sits in its allocation (default `RowMajor`; see [`OperandLayout`]).
        #[serde(default)]
        a_layout: OperandLayout,
        /// How the `B` tile sits in its allocation (default `RowMajor`).
        #[serde(default)]
        b_layout: OperandLayout,
        /// Rows of `A` and `D`: 128 (the default) or 64 (`tcgen05.mma.cta_group::1` with `M = 64`, non-`.ws`, **Layout F**,
        /// PTX ISA 9.5 9.7.18.10.5.6, Figures 221 and 222: "4x1 (1/2 datapath utilized)"). With `m = 128` row `r` of `D` is
        /// tensor-memory lane `r`. With `m = 64` row `r` is lane `32 * (r / 16) + d_lane + r % 16`: rows `16 w .. 16 w + 15`
        /// fill 16 of the 32 lanes of warp `w`'s quadrant, the lower half (`d_lane` 0) or the upper half (`d_lane` 16).
        #[serde(default = "default_tcgen05_m")]
        m: u32,
        /// The tensor-memory lane alignment of `D` for `m = 64`: 0 or 16 (the table's "Layout 0 or 16"; Figure 222's
        /// addresses `0x0000.0XXX | 0x0010.0XXX`, ...). Must be 0 for `m = 128`.
        #[serde(default)]
        d_lane: u32,
        /// The element type of `B` when it differs from `A`'s (`ab`): `None` (the default) means `ab`. PTX ISA 9.5 Table 53
        /// gives `.kind::f8f6f4` separate `atype` and `btype` fields (bits 7-9 and 10-12), so `A` and `B` may be different
        /// 8-bit float types (`Fp8E4M3FN`, `Fp8E5M2`); CUTLASS `mma_sm100_desc.hpp` agrees. For `F16`/`Bf16` the two must
        /// be the same type (`.kind::f16` has one `atype`/`btype` pair and PTX names no mixed form here). With 8-bit
        /// inputs `K` is 32 per instruction (`.kind::f8f6f4` dense) and a `Canonical` layout's core-matrix row is 16
        /// elements. `acc` is `F32` (a `Tensor` allocation of `F32`, `I32` or `U32`) or `F16` (see `acc`).
        #[serde(default, with = "crate::text::ek_opt")]
        b_ty: Option<ElementKind>,
        /// Negate every element of `A` (instruction-descriptor bit 13, PTX ISA 9.5 Tables 52-54 and 9.7.18.10.1 Table 64:
        /// supported for `.kind::f16`, `.kind::tf32` and `.kind::f8f6f4`; CUTLASS `mma_sm100_desc.hpp` `a_negate_` agrees,
        /// "valid only for F32F16Format and MXF8F6F4Format"). The product's sign flips; both negated cancel.
        #[serde(default)]
        negate_a: bool,
        /// Negate every element of `B` (bit 14); see `negate_a`.
        #[serde(default)]
        negate_b: bool,
        /// The `disable-output-lane` vector of `cta_group::1` (PTX ISA 9.5 9.7.18.10, `tcgen05.mma`): bit `l % 32` of
        /// element `l / 32` set means tensor-memory lane `l` is not updated with `D`. All zero (the default) writes every
        /// lane.
        #[serde(default)]
        disable_output_lane: [u32; 4],
        /// The block-scaled form (`.block_scale`, PTX ISA 9.5 9.7.18.10.7): `None` (the default) is the unscaled instruction.
        /// With `Some`, `ab` and `b_ty` are FP4 (`F4E2M1`) or, for `Mxf8f6f4`, an 8-bit float as well; `K` is 32 (`Mxf8f6f4`)
        /// or 64 (`Mxf4`, `Mxf4Nvf4`); `acc` is `F32`; no negation, MN-major layout, `m = 64` or output-lane disable. See
        /// [`Tcgen05BlockScale`] for what is modelled.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block_scale: Option<Tcgen05BlockScale>,
        /// `A` from **tensor memory** (`tcgen05.mma ... [a-tmem], b-desc, ...`): `None` (the default) reads `A` from the
        /// `Shared` tile `a`. With `Some`, `a` is not read (give it as `Place::Alloc` of the same allocation, index 0) and
        /// `a_layout` is `RowMajor`. See [`Tcgen05ATmem`] for the shapes admitted. **NVIDIA only: the interpreter and every
        /// emitter that does not print it refuse it by name.**
        #[serde(default, skip_serializing_if = "Option::is_none")]
        a_tmem: Option<Tcgen05ATmem>,
        /// The `.collector::a::*` usage of `A` (PTX ISA 9.5 9.7.18.10.10.1): `None` (the default) is the instruction's
        /// default, [`Tcgen05CollectorOp::Discard`]. **NVIDIA only: the interpreter and every emitter that does not print it
        /// refuse it by name.**
        #[serde(default, skip_serializing_if = "Option::is_none")]
        collector_a: Option<Tcgen05CollectorOp>,
    },
    /// `tcgen05.mma.cta_group::2` (ROADMAP U85): one matrix multiply and accumulate run jointly by the **two blocks of a
    /// pair**, the blocks whose rank in their cluster differs in the last bit only (PTX ISA 9.5 9.7.18.5.1), `D = A.B` or
    /// `A.B + D` over `m x n`. One thread of either block issues it and the other block "should be active and should not
    /// have exited" (9.7.18.5, Table 57).
    ///
    /// **How the operands are split** (CUTLASS `mma_traits_sm100.hpp`, the `2x1SM_SS` traits, commit `5c179edeb3e2`,
    /// BSD-3-Clause, facts only; one source): each block holds `m / 2` rows of `A` and `n / 2` columns of `B` in its own
    /// `Shared` memory at the places `a` and `b`, the even block the first half and the odd block the second. Each block's
    /// tensor allocation `d` holds `m / 2` rows of `D` (PTX 9.7.18.10.5, Layouts A and B, agrees): with `m = 256`, 128
    /// rows of `n` columns, row `r` at lane `r` (Layout A); with `m = 128`, 64 rows spread over the 128 lanes in `n / 2`
    /// columns (Layout B, "2x2").
    ///
    /// **All `tcgen05` instructions of a kernel take the same `.cta_group`** (PTX 9.7.18.10.10.1), so a kernel holding this
    /// statement holds no [`Stmt::Tcgen05Mma`] and no one-block [`Stmt::Tcgen05Cp`], and an emitter spells its `Tcgen05Alloc`, `Tcgen05Dealloc`,
    /// `Tcgen05RelinquishPermit`, `Tcgen05Commit` and `Tcgen05CommitMulticast` with `.cta_group::2` as well. The launch must name cluster
    /// dimensions with an even number of blocks.
    ///
    /// **Operands from tensor memory** (`a_tmem`, `block_scale`) are each block's own, as for [`Stmt::Tcgen05Mma`].
    /// `a_tmem` is admitted at `m = 256` only, where each block holds 128 rows of `A` in the one-block layout; where `A`
    /// sits for `m = 128` is not stated. `block_scale` takes `.kind::mxf8f6f4` at `K = 32` and the FP4 kinds at `K = 64`,
    /// and at `K = 96` and 128 for `m = 256` (PTX ISA 9.5 Table 50).
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation, so no result of it is checked here. Not modelled: sparse and `.ws` forms, and `K = 64` dense.
    Tcgen05MmaPair {
        /// Columns of `B` and `D` across both blocks: a multiple of 16 from 16 to 256 (a multiple of 32 for 8-bit integer
        /// inputs and for an MN-major 8-bit `B`; PTX ISA 9.5 Tables 50 and 65).
        n: u32,
        /// Rows of `A` and `D` across both blocks: 128 or 256.
        m: u32,
        /// The input element type, as [`Stmt::Tcgen05Mma`]'s `ab`.
        #[serde(with = "crate::text::ek")]
        ab: ElementKind,
        /// The element type of `B` when it differs from `ab`, as [`Stmt::Tcgen05Mma`]'s `b_ty`.
        #[serde(default, with = "crate::text::ek_opt")]
        b_ty: Option<ElementKind>,
        /// The accumulator element type, as [`Stmt::Tcgen05Mma`]'s `acc`.
        #[serde(with = "crate::text::ek")]
        acc: ElementKind,
        /// The first element of this block's `m / 2` rows of `A`: a `Place::Alloc` of a `Shared` allocation.
        a: Place,
        /// The first element of this block's `n / 2` columns of `B`: a `Place::Alloc` of a `Shared` allocation.
        b: Place,
        /// The `Tensor` allocation (index into [`KernelFn::allocs`]) holding this block's part of `D`.
        d: u32,
        /// The first column of `D` in tensor memory. An integer expression.
        d_col: ScalarExpr,
        /// Zero: `D = A.B`; nonzero: `D = A.B + D`. An integer expression.
        scale_d: ScalarExpr,
        /// How each block's part of `A` sits in its allocation.
        #[serde(default)]
        a_layout: OperandLayout,
        /// How each block's part of `B` sits in its allocation.
        #[serde(default)]
        b_layout: OperandLayout,
        /// Negate every element of `A`, as [`Stmt::Tcgen05Mma`]'s `negate_a`.
        #[serde(default)]
        negate_a: bool,
        /// Negate every element of `B`.
        #[serde(default)]
        negate_b: bool,
        /// This block's rows of `A` from its **tensor memory** (`[a-tmem]`), as [`Stmt::Tcgen05Mma`]'s `a_tmem`; `a`
        /// is then `Place::Alloc { alloc: a_tmem.alloc, index: 0 }`. `m = 256` only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        a_tmem: Option<Tcgen05ATmem>,
        /// Block scaling, as [`Stmt::Tcgen05Mma`]'s `block_scale`: the scale factors of this block's share, in its own
        /// tensor memory.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block_scale: Option<Tcgen05BlockScale>,
        /// The `disable-output-lane` vector of `cta_group::2`, **eight** words (PTX ISA 9.5 9.7.18.10, `tcgen05.mma`):
        /// bit 0 of element 0 is tensor-memory lane 0, and a set bit means that lane is not updated with `D`. The words are
        /// handed to the instruction as they are; PTX does not say there which block's lanes elements 4 to 7 cover. All
        /// zero (the default) writes every lane. A mask that is not all zero is refused with `block_scale` (the
        /// block-scaled syntax has no such operand) and in a kernel that holds a [`Stmt::Tcgen05Shift`].
        #[serde(default)]
        disable_output_lane: [u32; 8],
    },
    /// `tcgen05.cp` (ROADMAP U86): an asynchronous copy from `Shared` memory into **tensor memory**, issued by one
    /// thread (PTX ISA 9.5 9.7.18.9.2). The source is the matrix the descriptor at `src` with `layout` names; the
    /// destination is the `shape` block of the tensor allocation `d` from column `d_col`.
    ///
    /// **Ordering** (PTX 9.7.18.6.2): a `cp` and a later `tcgen05.mma` of the same thread that reads what it wrote are
    /// pipelined, so no wait is needed between them (for every shape but `.4x256b`, at the same address; for `.4x256b`,
    /// at any). Other observers wait for completion through a [`Stmt::Tcgen05Commit`] and its `mbarrier`.
    ///
    /// `two_block` is `.cta_group::2`: the thread's block **and its peer** each copy from their own shared memory into
    /// their own tensor memory. It follows the rules of [`Stmt::Tcgen05MmaPair`]: clusters of an even number of blocks,
    /// and every `tcgen05` instruction of the kernel with the same `.cta_group`.
    ///
    /// **Only an NVIDIA emitter lowers this**; every other emitter refuses it by name. The interpreter models the unicast
    /// `.128x256b` and `.128x128b` shapes, `.cta_group::1`, with or without decompression (`unpack`), a K-major `Canonical` source, swizzled or not (ROADMAP U61,
    /// `docs/design-wgmma-descriptors.md` 5m): lane `8 i + r` receives the 16-byte words at byte offsets `16 r + i * sbo + c * lbo`.
    /// It refuses every other form by name: PTX does not say what the multicast forms place where, and nothing here claims it.
    Tcgen05Cp {
        /// What is copied and how it is multicast.
        shape: Tcgen05CpShape,
        /// The decompression applied on the way; `None` copies the bytes as they are.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unpack: Option<Tcgen05CpUnpack>,
        /// The first element of the source matrix: a `Place::Alloc` of a `Shared` allocation.
        src: Place,
        /// The shared-memory descriptor's layout: a `Canonical` one (a descriptor cannot name `RowMajor`).
        layout: OperandLayout,
        /// The destination `Tensor` allocation (index into [`KernelFn::allocs`]).
        d: u32,
        /// The first destination column. An integer expression.
        d_col: ScalarExpr,
        /// `.cta_group::2` (`false`, the default, is `.cta_group::1`).
        #[serde(default)]
        two_block: bool,
    },
    /// A [`Stmt::Wgmma`] or [`Stmt::Tcgen05Mma`] whose operand **descriptor words are given by the kernel** (ROADMAP U99;
    /// CUTLASS builds a 64-bit shared-memory matrix descriptor itself and passes it). `a_desc` and `b_desc` are `U64`
    /// expressions: the word the instruction receives for `A` and for `B`, in place of the one an emitter builds from the
    /// operand's place and layout. `None` leaves that operand to `op`.
    ///
    /// `op` still names the memory each operand reads (its `a` and `b` places) and every rule of that statement applies, so
    /// the checker, the effects and the race rules see the same reads; **a descriptor that points anywhere else is the
    /// kernel's error**, and the checker cannot see it. An operand given a word takes the default `RowMajor` layout (the word
    /// says the layout). A `Wgmma` whose `A` is in registers takes no `a_desc`; a block-scaled `Tcgen05Mma` takes none.
    ///
    /// **Only an NVIDIA emitter lowers this.** A word names no element, so the interpreter and every other emitter refuse it
    /// by name; there is no emulation. The statement does not build a tensor-map descriptor.
    MmaRawDescriptor {
        /// The multiply: a `Wgmma` or a `Tcgen05Mma`.
        op: Box<Stmt>,
        /// The descriptor word for `A`. A `U64` expression.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        a_desc: Option<ScalarExpr>,
        /// The descriptor word for `B`. A `U64` expression.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        b_desc: Option<ScalarExpr>,
    },
    /// `wgmma.mma_async.sp.sync.aligned` (PTX ISA 9.5 9.7.17.6; ROADMAP U7): the warpgroup multiply whose `A` is
    /// **structured sparse**, half of each row being zeros that are not stored. `op` is a [`Stmt::Wgmma`] giving `n`, the
    /// types, the accumulator fragment `d`, `scale_d`, the operands and their layouts, read with these differences:
    ///
    /// - **`K` is twice the dense `K` of the type**: 32 for `F16` and `Bf16` (2:4, two non-zeros in each group of four),
    ///   16 for `tf32` (1:2), 64 for the 8-bit floats and `I8`/`U8` (2:4). `B` is `n x K`, so a `B` row is twice as long.
    /// - **`A` is stored packed**, `64 x K/2`: only the non-zeros, in the tile shape, layouts and register fragment length
    ///   of the dense `A` of `op`.
    /// - An integer `n` also reaches 240 and 256. There is no `b1` form.
    /// - An operand in memory needs a `Canonical` layout (the hardware has no row-major one, and nothing here runs this
    ///   statement on the CPU).
    ///
    /// `meta` is this thread's `.b32` sparsity metadata (the positions of the non-zeros; a `U32` expression, which may
    /// differ from thread to thread) and `sel` the sparsity selector: which pair of threads in each four supplies the
    /// metadata, 0 or 1 for `F16`, `Bf16` and `tf32`, and 0 (every thread) for the 8-bit types. The ISA makes a metadata
    /// value that names one position twice undefined behaviour; it is not checked.
    ///
    /// **NVIDIA only** (`sm_90a`): the interpreter and `unpopped-cpu-c` refuse it by name, and no emitter in this
    /// repository prints it.
    WgmmaSparse {
        /// The multiply: a `Wgmma`.
        op: Box<Stmt>,
        /// The sparsity metadata register. A `U32` expression.
        meta: ScalarExpr,
        /// The sparsity selector.
        sel: u32,
    },
    /// `tcgen05.shift.down` (ROADMAP U98): move the rows of an 8-column (32-byte) strip of **tensor memory** down by one
    /// row, issued by one thread for the 32 lanes from `lane` (PTX ISA 9.5 9.7.18.9.3: "the shifting of 32-byte elements
    /// downwards across all the rows, except the last, by one row", the lane of the address "aligned to 32"). Row
    /// `lane + r` moves to row `lane + r + 1` for `r` in `0..31`; what row `lane + 31` held is gone.
    ///
    /// PTX does not say what row `lane` holds afterwards, so the oracle leaves it **uninitialised**: a read of it traps
    /// until something writes it. A `lane` that is not 0, 32, 64 or 96 traps (`KernelTrap::TmemMisuse`).
    ///
    /// Asynchronous: other observers wait for completion through a [`Stmt::Tcgen05Commit`] and its `mbarrier`. In the
    /// oracle it completes at issue.
    ///
    /// `two_block` is `.cta_group::2` (the thread's block and its peer), under the rules of [`Stmt::Tcgen05MmaPair`]; the
    /// oracle refuses it by name. No emitter in this repository lowers either form.
    Tcgen05Shift {
        /// The `Tensor` allocation shifted in place (index into [`KernelFn::allocs`]), at least 8 columns.
        d: u32,
        /// The first of the 32 lanes. An integer expression: 0, 32, 64 or 96.
        lane: ScalarExpr,
        /// The first of the 8 columns. An integer expression.
        col: ScalarExpr,
        /// `.cta_group::2` (`false`, the default, is `.cta_group::1`).
        #[serde(default)]
        two_block: bool,
    },
    /// `tcgen05.alloc.cta_group::1` (ROADMAP U8c slice 4): allocate `ncols` columns of tensor memory, the whole of the
    /// declared `Tensor` allocation `d` (`128 * ncols` elements). PTX ISA 9.5 9.7.18.1.2 and 9.7.18.7.1: "The unit of
    /// allocation is 32 columns and the number of columns being allocated must be a power of 2", `nCols` "in the range
    /// [32, 512]", "All of the Tensor Memory that was allocated in a kernel, must be explicitly deallocated before the
    /// kernel exits", "it is illegal for a CTA to perform tcgen05.alloc after any of its constituent threads execute
    /// tcgen05.relinquish_alloc_permit", "The number of columns allocated must not increase between any two allocations
    /// in the execution order within the CTA". `.sync.aligned` means a whole warp issues it: the oracle acts on the
    /// warp's first lane and ignores the other lanes. A `Tcgen05Mma` or `Tcgen05Ld` on a `Tensor` allocation that is not
    /// allocated traps (`KernelTrap::TmemMisuse`). The address `tcgen05.alloc` writes to `[dst]` is not modelled: the
    /// allocation is named by its index and addressed by column. `.exclusive` and `cta_group::2` are not modelled.
    Tcgen05Alloc {
        /// The `Tensor` allocation (index into [`KernelFn::allocs`]).
        d: u32,
        /// Columns: a power of two from 32 to 512, equal to the allocation's declared columns.
        ncols: u32,
    },
    /// `tcgen05.dealloc.cta_group::1`: release the `ncols` columns of the allocated `Tensor` allocation `d` (the same
    /// count it was allocated with). Issued by one warp, as [`Stmt::Tcgen05Alloc`].
    Tcgen05Dealloc {
        /// The `Tensor` allocation.
        d: u32,
        /// Columns, as allocated.
        ncols: u32,
    },
    /// `tcgen05.relinquish_alloc_permit.cta_group::1`: this CTA will allocate no more tensor memory. A later
    /// [`Stmt::Tcgen05Alloc`] in the block traps.
    Tcgen05RelinquishPermit,
    /// `tcgen05.commit`: arrive (a release-class arrival, like [`Stmt::MbarArrive`] without a transaction count) on the
    /// `mbarrier` at `bar` once the thread's earlier [`Stmt::Tcgen05Mma`] have completed. In the oracle they completed at
    /// issue.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05Commit {
        /// The barrier: a `Place::Alloc` of a `Shared` 64-bit element.
        bar: Place,
    },
    /// `tcgen05.commit` with `.multicast::cluster` (ROADMAP U95): once the thread's earlier asynchronous `tcgen05`
    /// operations have completed, one arrival on the `mbarrier` **at the same offset as `bar`** in the shared memory of
    /// every block of the cluster that `cta_mask` names, bit `i` for cluster rank `i` (PTX ISA 9.5 9.7.18.12.1).
    ///
    /// `mask32` picks the qualifier: `false` is `.multicast::cluster::16b` (an emitter passes the low 16 bits of
    /// `cta_mask`), `true` is `.multicast::cluster::32b`, which PTX supports on fewer targets. The launch must name cluster dimensions. In a kernel
    /// with a [`Stmt::Tcgen05MmaPair`] an emitter spells it `.cta_group::2`, as every `tcgen05` instruction there.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation, so no arrival of it is checked here. Not modelled: `.sync_restrict::shared::read::mma::a`.
    Tcgen05CommitMulticast {
        /// The issuing block's barrier: a `Place::Alloc` of a `Shared` 64-bit element.
        bar: Place,
        /// Which blocks of the cluster are signalled: a `U32` expression.
        cta_mask: ScalarExpr,
        /// The 32-bit form (`false`, the default, is the 16-bit one).
        #[serde(default)]
        mask32: bool,
    },
    /// `tcgen05.ld`: each thread reads tensor memory into its `Private` allocation `dst`; [`TmemShape::cell`] says
    /// which cell register `r` (element `r` of `dst`) takes, for `r` in `0 .. shape.registers() * count`. Warp `w` of
    /// the block reaches lanes `32 * (w % 4)` .. `+ 32`; with the default `.32x32b` its lane `l` reads `count`
    /// consecutive columns from `col` of lane `32 * (w % 4) + l`. Not a rendezvous in the oracle (the reads are logged
    /// accesses, ordered by the barrier the consumer waited on). With `red` it is
    /// `tcgen05.ld.red`: the loaded values also reduce to one per thread. With `compress` it is
    /// `tcgen05.ld.spcompress` (a [`Tcgen05Compress`]): `dst` then receives `count / 2` kept values.
    ///
    /// The load is asynchronous: until this thread's [`Stmt::Tcgen05WaitLd`], a write of a cell it read is a
    /// `KernelTrap::WriteToInFlightAsyncRead`. Reading `dst` needs no wait (PTX ISA 9.5 9.7.18.6.4.5: a true register
    /// dependency is respected).
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05Ld {
        /// The `Tensor` allocation read.
        src: u32,
        /// The first column. An integer expression.
        col: ScalarExpr,
        /// `.num`, the repetitions of `shape` (columns, for `.32x32b`): a power of two up to `shape.max_count()`.
        count: u32,
        /// The `Private` allocation receiving them (at least `shape.registers() * count` elements of the tensor
        /// element type).
        dst: u32,
        /// Which cells each thread moves.
        #[serde(default, skip_serializing_if = "TmemShape::is_default")]
        shape: TmemShape,
        /// `.pack::16b`: every register is two 16-bit elements, the low halves of two adjacent columns, so the
        /// access is twice as wide. `dst` then has a 16-bit element type and at least `2 * shape.registers() *
        /// count` elements; element `2 r` is the first column of register `r`'s pair, `2 r + 1` the second. PTX does
        /// not say which half of the hardware register each takes, and neither does this model.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pack: bool,
        /// `.red`: also reduce this thread's loaded values to one (`.32x32b` and `.16x32bx2` only).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        red: Option<Tcgen05Reduce>,
        /// `.spcompress`: keep two of every four loaded values and index them (`.32x32b`, `f32`, `count` at least 4,
        /// no `pack`); `dst` is then the compressed values. With `red`, the same operator and `.abs`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compress: Option<Tcgen05Compress>,
    },
    /// `tcgen05.st` (union rows CuTe 46, Triton 59, CUTLASS 67): each thread writes its `Private` allocation `src`
    /// into the cells [`Stmt::Tcgen05Ld`] of the same `shape` reads. Two threads that write one cell race, so do two
    /// warps of one block that reach the same lane.
    ///
    /// The store is asynchronous: until this thread's [`Stmt::Tcgen05WaitSt`], any access of a cell it wrote (by any
    /// thread) is a `KernelTrap::TensorStoreUnwaited`, and an access not ordered after that wait is a `DataRace`.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05St {
        /// The `Tensor` allocation written.
        dst: u32,
        /// The first column. An integer expression.
        col: ScalarExpr,
        /// `.num`, the repetitions of `shape` (columns, for `.32x32b`): a power of two up to `shape.max_count()`.
        count: u32,
        /// The `Private` allocation holding them (at least `shape.registers() * count` elements of the tensor element
        /// type).
        src: u32,
        /// Which cells each thread moves.
        #[serde(default, skip_serializing_if = "TmemShape::is_default")]
        shape: TmemShape,
        /// `.unpack::16b`: the reverse of [`Stmt::Tcgen05Ld`]'s `pack`. `src` has a 16-bit element type, and each
        /// element goes to the low half of its own cell (PTX ISA 9.5 9.7.18.10.4.1: a 16-bit element of tensor memory
        /// is in the lower 16 bits). PTX does not state the upper half; the oracle writes zero, so do not rely on it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pack: bool,
    },
    /// `tcgen05.wait::ld`: this thread's earlier [`Stmt::Tcgen05Ld`]s have completed, so the cells they read may be
    /// written by an access ordered after this point. PTX also makes the warp rendezvous here; the oracle does not.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05WaitLd,
    /// `tcgen05.wait::st`: this thread's earlier [`Stmt::Tcgen05St`]s have completed. The stored cells are visible to
    /// an access ordered after this point. PTX also makes the warp rendezvous here; the oracle does not.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05WaitSt,
    /// `tcgen05.fence::before_thread_sync` (`after == false`) or `tcgen05.fence::after_thread_sync` (`after == true`)
    /// (union rows CUDA 24, CuTe 53). Before: this thread's earlier asynchronous tcgen05 operations are ordered before
    /// its later thread synchronization (a barrier, an `mbarrier`, a cluster sync). After: its later tcgen05
    /// operations are ordered after its earlier thread synchronization. An ordering statement only: it takes no count
    /// and waits for nothing, and the oracle treats it as an ordering edge that changes no state and traps nothing.
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    Tcgen05Fence {
        /// `true` for `::after_thread_sync`, `false` for `::before_thread_sync`.
        after: bool,
    },
    /// An asynchronous copy of `elems` contiguous elements from the global buffer place `src` to the `Shared`
    /// allocation place `dst`, issued by one thread (`cp.async`; ROADMAP U8 S1, `docs/options-u8-copy-atoms.md`). It
    /// lands only when a later [`Stmt::AsyncWait`] covers its group: `elems` times the element size is 4, 8 or 16
    /// bytes. The oracle reads the source at issue and writes the destination at the wait (issue and landing are both
    /// logged writes, as the hardware may write any time after issue), so reading or
    /// overwriting those elements in between is the typed `KernelTrap::AsyncRace`; a copy never waited for is
    /// `KernelTrap::AsyncUnwaited`. `unpopped-cpu-c` performs the copy at issue (a correct kernel cannot tell).
    ///
    /// This crate only describes the statement and its oracle runs a thread in order. Emitter authors who lower it to a
    /// device wait are responsible for their own review.
    CopyAsync {
        /// The first destination element: a `Shared` allocation place.
        dst: Place,
        /// The first source element: a place of a readable global buffer of the same element type.
        src: Place,
        /// How many consecutive elements.
        elems: u32,
        /// How many of the `elems` source elements are read (`cp.async ... src-size`; ROADMAP U13): the rest of the
        /// destination is **zero-filled**, and `0` reads nothing at all, so a predicated-off copy may point anywhere. `None` is
        /// all of them. An integer expression; above `elems` is a trap.
        #[serde(default)]
        valid: Option<ScalarExpr>,
        /// The cache operator (`.ca`, `.cg`); the oracle ignores it.
        #[serde(default)]
        cache: CacheHint,
        /// The L2 prefetch size in bytes (`.L2::64B`, `128B`, `256B`); the oracle ignores it.
        #[serde(default)]
        l2_prefetch: Option<u32>,
    },
    /// A bulk copy of `elems` contiguous elements from the global buffer place `src` to the `Shared` allocation place
    /// `dst`, issued by one thread, that **completes on an `mbarrier`** (`cp.async.bulk.shared::cluster.global.
    /// mbarrier::complete_tx::bytes`; ROADMAP U8c slice 2). The copy is `elems` times the element size bytes, a multiple of
    /// 16. When the data has landed the hardware does a [`Stmt::MbarCompleteTx`] of those bytes on `bar`; the issuing
    /// thread (or another) announces them with [`Stmt::MbarArrive`]'s `tx`, and a consumer that
    /// [`Stmt::MbarWait`]s on the phase then sees the tile. The oracle lands the data at issue (a logged `Shared` write by
    /// the issuing thread) and then does the `complete_tx`, a release-class access, so a thread that reads the tile
    /// without an acquire on the barrier is a `DataRace`. This is the 1-D bulk form: a tensor-map (descriptor) copy is a
    /// later slice. `unpopped-cpu-c` refuses it (it cannot block a thread on the barrier).
    ///
    /// **NVIDIA only:** emitters for other manufacturers decline it.
    CopyBulk {
        /// The first destination element: a `Shared` allocation place.
        dst: Place,
        /// The first source element: a place of a readable global buffer of the same element type.
        src: Place,
        /// How many consecutive elements; `elems` times the element size is a multiple of 16 bytes.
        elems: u32,
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
    },
    /// [`Stmt::CopyBulk`] with `.multicast::cluster` (ROADMAP U93, U83): the source is copied to the same offset as
    /// `dst` in the shared memory of every block of the cluster that `cta_mask` names (bit `i` for cluster rank `i`),
    /// and the completion is signalled on the `mbarrier` at the same offset as `bar` in each of them (PTX ISA 9.5
    /// 9.7.10.28.4.1). `mask32` picks `.multicast::cluster::32b`; `false` is `::16b` (an emitter passes the low 16 bits).
    /// The launch must name cluster dimensions.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation. The tensor-map (descriptor) form of the multicast copy is not modelled.
    CopyBulkMulticast {
        /// The first destination element, by this block's own: a `Shared` allocation place.
        dst: Place,
        /// The first source element: a place of a readable global buffer of the same element type.
        src: Place,
        /// How many consecutive elements, as [`Stmt::CopyBulk`]'s.
        elems: u32,
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
        /// Which blocks of the cluster receive it: a `U32` expression.
        cta_mask: ScalarExpr,
        /// The 32-bit form (`false`, the default, is the 16-bit one).
        #[serde(default)]
        mask32: bool,
    },
    /// Fill a bit-addressed FP4 tile: copy `groups` groups of 16 `F4E2M1` elements from the packed global buffer place `src`
    /// into the **byte** (`U8`) `Shared` allocation place `dst`, one 16-byte slot per group: the 8 data bytes (KISS packing,
    /// two per byte, low nibble = even index) then 8 bytes of padding (PTX ISA 9.5 Figure 207, "16 elements of 4-bit
    /// floating point type, with 64-bit padding at the end"), issued by one thread and completing on an `mbarrier` like
    /// [`Stmt::CopyBulk`] (`groups * 16` bytes). It moves whole bytes, so it is not a sub-byte `Store` (U8c design note
    /// 5j; U9b's read-only sub-byte buffers are unchanged). The pad bytes are written zero by the oracle and are
    /// unspecified by PTX. FP6 sources wait on a KISS pin for their buffer packing. **Tags:** the padding rule is PTX's for
    /// `.kind::mxf8f6f4`; for the unscaled `.kind::f8f6f4` it is "inferred, CUTLASS-shared tags, PTX silent" (PM ruling
    /// 2026-11-26), and the nibble order inside the slot is assumed to carry over from the buffer packing.
    ///
    /// **NVIDIA only:** as [`Stmt::CopyBulk`]; emitters for other manufacturers decline it.
    CopyUnpack {
        /// The first destination byte: a `Shared` `U8` allocation place.
        dst: Place,
        /// The first source element: a place of a readable global `F4E2M1` buffer.
        src: Place,
        /// How many groups of 16 elements (each becoming one 16-byte slot).
        groups: u32,
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
    },
    /// A bulk copy of one tile of a tensor into the `Shared` allocation place `dst`, issued by one thread, that takes
    /// the tensor's shape from a **tensor map** and completes on an `mbarrier`
    /// (`cp.async.bulk.tensor.{1d..5d}.shared::cta.global.mbarrier::complete_tx::bytes`; ROADMAP U82). The tensor map
    /// is an opaque 128-byte object the host builds (base, dimensions, strides, tile box, swizzle, fill): `map` is the
    /// first of its 16 elements in a 64-bit global buffer. `src` names the buffer the map was built over, so that
    /// effects see the read; a map built over another buffer is the host's error. The box, and so the number of bytes
    /// completed, is in the map, so the checker cannot bound the destination. **Only an NVIDIA emitter lowers it**: the
    /// interpreter and `unpopped-cpu-c` refuse it by name, with no emulation.
    CopyTensor {
        /// The first destination element: a `Shared` allocation place of the source buffer's element type.
        dst: Place,
        /// The buffer parameter the tensor map describes.
        src: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// Where the tile starts, in elements: one integer expression per tensor dimension (1 to 5), the fastest
        /// moving dimension first.
        coords: Vec<ScalarExpr>,
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
        /// Empty for the tile mode. Otherwise the **im2col** mode (`.im2col`; PTX ISA 5.5.4): the tensor is a batch of
        /// images (3 to 5 dimensions, NWC, NHWC or NDHWC), `coords` places the filter base, and the pixels under one
        /// filter position are unrolled into a column. These are the im2col offsets added to the filter base, one
        /// integer per spatial dimension (two fewer than `coords`), width first. The bounding box,
        /// pixels-per-column and channels-per-pixel are in the map. The `.im2col::w` and `.im2col::w::128` modes are
        /// not modelled.
        #[serde(default)]
        im2col_offsets: Vec<ScalarExpr>,
        /// An L2 eviction priority for the global memory the copy touches (the `cache_policy` operand with
        /// `.L2::cache_hint`; see [`L2Eviction`]). A hint: it changes no value.
        #[serde(default)]
        l2: Option<L2Policy>,
    },
    /// [`Stmt::CopyTensor`] with `.multicast::cluster`: the tile is copied to the same offset as `dst` in the shared
    /// memory of every block of the cluster that `cta_mask` names (bit `i` for cluster rank `i`), and the completion is
    /// signalled on the `mbarrier` at the same offset as `bar` in each of them. `mask32` picks the 32-bit mask form;
    /// `false` is the 16-bit one (an emitter passes the low 16 bits). Every other field is as [`Stmt::CopyTensor`]'s. The
    /// launch must name cluster dimensions, and the program supplies the mask.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation.
    CopyTensorMulticast {
        /// The first destination element, by this block's own: a `Shared` allocation place of the source buffer's element type.
        dst: Place,
        /// The buffer parameter the tensor map describes.
        src: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// Where the tile starts, as in [`Stmt::CopyTensor`].
        coords: Vec<ScalarExpr>,
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
        /// The im2col offsets, as in [`Stmt::CopyTensor`]; empty for the tile mode.
        #[serde(default)]
        im2col_offsets: Vec<ScalarExpr>,
        /// An L2 eviction priority, as in [`Stmt::CopyTensor`].
        #[serde(default)]
        l2: Option<L2Policy>,
        /// Which blocks of the cluster receive it: a `U32` expression.
        cta_mask: ScalarExpr,
        /// The 32-bit form (`false`, the default, is the 16-bit one).
        #[serde(default)]
        mask32: bool,
    },
    /// Ask for one tile of a tensor to be brought into the L2 cache, with the tensor map and coordinates of a
    /// [`Stmt::CopyTensor`] (`cp.async.bulk.prefetch.tensor.{1d..5d}.L2.global`; ROADMAP U82). It changes no value
    /// and completes on nothing. **Only an NVIDIA emitter lowers it**: the interpreter and `unpopped-cpu-c` refuse it
    /// by name.
    PrefetchTensor {
        /// The buffer parameter the tensor map describes.
        src: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// Where the tile starts, as in [`Stmt::CopyTensor`].
        coords: Vec<ScalarExpr>,
        /// An L2 eviction priority for the global memory the prefetch touches (the `cache_policy` operand with
        /// `.L2::cache_hint`; see [`L2Eviction`]). A hint: it changes no value.
        #[serde(default)]
        l2: Option<L2Policy>,
    },
    /// A bulk copy of one tile from the `Shared` allocation place `src` into the tensor a tensor map describes, issued
    /// by one thread (`cp.async.bulk.tensor.{1d..5d}.global.shared::cta.bulk_group`, and with `reduce`
    /// `cp.reduce.async.bulk.tensor`; ROADMAP U82). It joins this thread's open bulk group, as a
    /// [`Stmt::CopyBulkStore`] does: [`Stmt::BulkCommit`] closes the group and [`Stmt::BulkWait`] waits for it. The
    /// map, `dst` and `coords` are as in [`Stmt::CopyTensor`]. **Only an NVIDIA emitter lowers it**: the interpreter
    /// and `unpopped-cpu-c` refuse it by name.
    CopyTensorStore {
        /// The buffer parameter the tensor map describes, which must be writable.
        dst: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// Where the tile starts, as in [`Stmt::CopyTensor`].
        coords: Vec<ScalarExpr>,
        /// The first source element: a `Shared` allocation place of the destination buffer's element type.
        src: Place,
        /// Combine each element with what is there instead of overwriting it. Not `Exchange`; `And`, `Or` and `Xor`
        /// take integers, `Inc` and `Dec` take `U32`.
        #[serde(default)]
        reduce: Option<AtomicOp>,
        /// The **im2col** mode without offsets (`.im2col_no_offs`; PTX ISA 5.5.4): the tensor is a batch of images, so
        /// there are 3 to 5 `coords`. `.im2col_no_offs::w` is not modelled.
        #[serde(default)]
        im2col: bool,
        /// An L2 eviction priority for the global memory the store touches (the `cache_policy` operand with
        /// `.L2::cache_hint`; see [`L2Eviction`]). A hint: it changes no value.
        #[serde(default)]
        l2: Option<L2Policy>,
    },
    /// A bulk copy of **four rows** of a two-dimensional tensor, picked by the program, into the `Shared` allocation place
    /// `dst`, issued by one thread and completing on an `mbarrier` as [`Stmt::CopyTensor`] does
    /// (`cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes`; PTX ISA 9.5 section
    /// 5.5.3.4; ROADMAP U103). The four rows are not contiguous: each starts at column `col` of the row `rows[i]`, and the map's
    /// box is one row tall, so the destination holds the four rows one after another. `src`, `map` and `bar` are as in
    /// [`Stmt::CopyTensor`], and the map must describe a two-dimensional tensor (the checker cannot see the map). The
    /// coordinates are 32-bit and must not be negative. **Only an NVIDIA emitter lowers it** (PTX: `sm_100` or later
    /// for a `shared::cta` destination, `sm_100a` for `shared::cluster`): the interpreter and `unpopped-cpu-c` refuse it by name,
    /// with no emulation.
    GatherTensor {
        /// The first destination element: a `Shared` allocation place of the source buffer's element type.
        dst: Place,
        /// The buffer parameter the tensor map describes.
        src: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// The column the four rows start at: one integer expression.
        col: ScalarExpr,
        /// The four rows, as integer expressions, in the order they land in the destination.
        rows: [ScalarExpr; 4],
        /// The `mbarrier` (a `Shared` 64-bit element) the copy completes on.
        bar: Place,
    },
    /// The reverse of [`Stmt::GatherTensor`]: one tile of four rows in the `Shared` allocation place `src` is written
    /// to four non-contiguous rows of the two-dimensional tensor a tensor map describes, issued by one thread
    /// (`cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group`; PTX ISA 9.5 section 5.5.3.4; ROADMAP
    /// U103). It joins this thread's open bulk group like [`Stmt::CopyTensorStore`]. There is no reducing form: PTX has
    /// none for `scatter4`. **Only an NVIDIA emitter lowers it** (PTX: `sm_100a`): the interpreter and `unpopped-cpu-c` refuse
    /// it by name.
    ScatterTensor {
        /// The buffer parameter the tensor map describes, which must be writable.
        dst: u32,
        /// The first element of the tensor map: a place of a readable 64-bit global buffer.
        map: Place,
        /// The column each row starts at, as in [`Stmt::GatherTensor`].
        col: ScalarExpr,
        /// The four destination rows, in the order they are taken from the source.
        rows: [ScalarExpr; 4],
        /// The first source element: a `Shared` allocation place of the destination buffer's element type.
        src: Place,
    },
    /// Change one field of a tensor map (`tensormap.replace.tile.{field}.{global,shared::cta}.b1024`; PTX ISA
    /// 9.7.10.29; ROADMAP U82). A tensor map is an opaque 128-byte object the host builds. `map` is the first of its 16
    /// 64-bit elements, in a writable global buffer or a `Shared` array. PTX makes the change a weak memory operation
    /// on the whole object, and a consumer reads the map through a separate (tensormap) proxy: order the two with
    /// [`Stmt::TensorMapFence`], or move a map built in `Shared` out with [`Stmt::TensorMapCopyFence`]. The
    /// `.alloc_class` qualifier is not modelled. **Only an NVIDIA emitter lowers it**: the interpreter and
    /// `unpopped-cpu-c` refuse it by name.
    TensorMapReplace {
        /// The first element of the tensor map.
        map: Place,
        /// Which field, and its new value.
        field: TensorMapField,
    },
    /// One side of the ordering between this thread's ordinary accesses to a tensor map and the tensormap proxy
    /// (`fence.proxy.tensormap::generic.{release,acquire}.{scope}`; PTX ISA 9.7.15.4; ROADMAP U82). With `acquire`
    /// `None` it is the **release**, after the changes; with a map it is the **acquire** of that map's 128 bytes,
    /// before it is consumed. `scope` is `Block`, `Cluster`, `Device` or `System`. **Only an NVIDIA emitter lowers
    /// it**: the interpreter and `unpopped-cpu-c` refuse it by name.
    TensorMapFence {
        /// Who can observe the ordering.
        scope: crate::exec::Scope,
        /// The first element of the map to acquire, a place of a 64-bit global buffer; `None` for the release.
        #[serde(default)]
        acquire: Option<Place>,
    },
    /// Copy a 128-byte tensor map from `Shared` to global memory and release it to the tensormap proxy, in one
    /// instruction (`tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.{scope}.sync.aligned`; PTX
    /// ISA 9.7.15; ROADMAP U82). The lanes of a subgroup execute it together, so it may not sit under control that
    /// differs between threads. The consumer still needs the acquire side of [`Stmt::TensorMapFence`]. **Only an
    /// NVIDIA emitter lowers it**: the interpreter and `unpopped-cpu-c` refuse it by name.
    TensorMapCopyFence {
        /// The first element of the destination map: a place of a writable 64-bit global buffer.
        dst: Place,
        /// The first element of the source map: a `Shared` 64-bit array place.
        src: Place,
        /// Who can observe the ordering: `Block`, `Cluster`, `Device` or `System`.
        scope: crate::exec::Scope,
    },
    /// Close this thread's open [`Stmt::CopyAsync`] copies into one group (`cp.async.commit_group`). A commit with
    /// no open copy still makes a group, as on hardware, so that wait counts line up.
    ///
    /// This crate only describes the statement and its oracle runs a thread in order. Emitter authors who lower it to a
    /// device wait are responsible for their own review.
    AsyncCommit,
    /// Wait until at most `pending` of this thread's committed groups are still in flight
    /// (`cp.async.wait_group`); the older ones land. Copies not yet committed are not waited for.
    ///
    /// This crate only describes the statement and its oracle runs a thread in order. Emitter authors who lower it to a
    /// device wait are responsible for their own review.
    AsyncWait {
        /// How many of the newest groups may stay in flight.
        pending: u32,
    },
    /// A bulk copy of `elems` contiguous elements from the `Shared` allocation place `src` to the global buffer place
    /// `dst`, issued by one thread (`cp.async.bulk.global.shared::cta.bulk_group`; ROADMAP U88). The copy is `elems`
    /// times the element size bytes, a multiple of 16. It joins this thread's open bulk group: [`Stmt::BulkCommit`]
    /// closes the group and [`Stmt::BulkWait`] waits for it. No `mbarrier` is involved.
    ///
    /// Until the covering wait, any access to a destination element is `KernelTrap::BulkStoreRace`, and a store to a
    /// source element is `KernelTrap::WriteToInFlightAsyncRead`. The source is read through the asynchronous proxy, so
    /// a thread that stored it needs [`Stmt::ProxyFence`] over `Shared` first, and an earlier generic store to the
    /// destination needs one over `Global`. A thread that finishes without having waited is `KernelTrap::AsyncUnwaited`.
    /// The oracle reads the source at issue and writes the destination at the wait. `unpopped-cpu-c` refuses it.
    ///
    /// A [`Place::Peer`] destination writes another device's copy of the buffer (ROADMAP U94). **Only an NVIDIA emitter
    /// lowers that form**; the interpreter refuses it by name.
    CopyBulkStore {
        /// The first destination element: a place of a writable global buffer, this device's or a peer's.
        dst: Place,
        /// The first source element: a `Shared` allocation place of the same element type.
        src: Place,
        /// How many consecutive elements; `elems` times the element size is a multiple of 16 bytes.
        elems: u32,
    },
    /// [`Stmt::CopyBulkStore`] that combines each source element into the destination element with `op` instead of
    /// overwriting it (`cp.reduce.async.bulk.global.shared::cta.bulk_group`; ROADMAP U94). It joins the same bulk
    /// group. Each element's combine is atomic on its own (PTX ISA 9.5 9.7.10.28.4.2; the default `.relaxed.sys` is the
    /// only form modelled), and `Add` on `F16`/`Bf16` is `.add.noftz`.
    ///
    /// `op` and the element type: `Add` takes `U32`, `I32`, `U64`, `F16`, `Bf16`, `F32`, `F64`; `Min` and `Max` take
    /// `U32`, `I32`, `U64`, `I64`, `F16`, `Bf16`; `Inc` and `Dec` take `U32`; `And`, `Or` and `Xor` take 32 or 64-bit
    /// integers. `Exchange` is not a reduction.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation.
    CopyBulkReduce {
        /// The first destination element: a place of a read-write global buffer, this device's or a peer's.
        dst: Place,
        /// The first source element: a `Shared` allocation place of the same element type.
        src: Place,
        /// How many consecutive elements; `elems` times the element size is a multiple of 16 bytes.
        elems: u32,
        /// The combine.
        op: AtomicOp,
    },
    /// A bulk copy from this block's `Shared` memory into the `Shared` memory of **another block of the cluster**,
    /// completing on an `mbarrier` of that block (`cp.async.bulk.shared::cluster.shared::cta`, and with `op`
    /// `cp.reduce.async.bulk.shared::cluster.shared::cta`; PTX ISA 9.5 9.7.10.28.4.1 and .2; ROADMAP U94). The
    /// destination must be a different block from the one that runs it (PTX leaves the same block undefined; the rank
    /// is a run-time value, so the checker cannot see it). The launch must name cluster dimensions.
    ///
    /// With `op`: `Add` takes `U32`, `I32`, `U64`; `Min` and `Max` take `U32`, `I32`; `Inc` and `Dec` take `U32`; `And`,
    /// `Or` and `Xor` take 32-bit integers. These are fewer than a global destination's.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation.
    CopyBulkCluster {
        /// The first destination element: a [`Place::ClusterPeer`].
        dst: Place,
        /// The first source element: a `Shared` allocation place of the same element type.
        src: Place,
        /// How many consecutive elements; `elems` times the element size is a multiple of 16 bytes.
        elems: u32,
        /// The combine, or `None` to overwrite.
        #[serde(default)]
        op: Option<AtomicOp>,
        /// The `mbarrier` the copy completes on: the one at this `Shared` 64-bit place **in the destination block**.
        bar: Place,
    },
    /// Store one element into the `Shared` memory of **another block of the cluster** and complete its size in bytes on
    /// an `mbarrier` of that block (`st.async.shared::cluster.mbarrier::complete_tx::bytes`, PTX ISA 9.5 9.7.10.12);
    /// with `op`, combine the value into the element instead (`red.async.relaxed.cluster.shared::cluster`, 9.7.15.7).
    /// ROADMAP U92. The launch must name cluster dimensions, and the cluster must have more than one block. With `op`
    /// the destination must be a different block from the one that runs it (the rank is a run-time value, so the checker
    /// cannot see it).
    ///
    /// Without `op` the element is 32 or 64 bits. With `op`: `Add` takes `U32`, `I32`, `U64`; `Min` and `Max` take
    /// `U32`, `I32`; `Inc` and `Dec` take `U32`; `And`, `Or` and `Xor` take 32-bit integers.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation. `value` may be a packed value of the destination's element type, stored to that many consecutive elements: two lanes of a 32- or 64-bit element (`.v2`), four of a 32-bit element (`.v4`), or any lanes that make 128 bits (`.b128`; PTX ISA 9.5 9.7.10.12, `.b128` from PTX 9.2). The destination must be aligned to the whole vector (PTX leaves a misaligned one undefined; the index is a run-time value, so the checker cannot see it), and the barrier receives the vector's size in bytes. A combine (`op`) takes one element only: `red.async` has no vector form. The release forms into global memory are [`Stmt::ReleaseAsyncGlobal`].
    StoreAsyncCluster {
        /// The destination element: a [`Place::ClusterPeer`].
        dst: Place,
        /// The value, of the destination's element type.
        value: ScalarExpr,
        /// The combine, or `None` to overwrite.
        #[serde(default)]
        op: Option<AtomicOp>,
        /// The `mbarrier` the store completes on: the one at this `Shared` 64-bit place **in the destination block**.
        bar: Place,
    },
    /// Make the `mbarrier` at `bar`, in this block's own `Shared` memory, receive an arrival when every
    /// [`Stmt::CopyAsync`] this thread issued earlier has landed (`cp.async.mbarrier.arrive`, PTX ISA 9.5
    /// 9.7.15.16.18; ROADMAP U92). Without `noinc` it first adds one to the pending count, so the arrival nets to zero
    /// in the current phase; with `noinc` the barrier's initial count must already include it. The thread does not block.
    ///
    /// **Only an NVIDIA emitter lowers this.** The interpreter and every other emitter refuse it by name; there is no
    /// emulation.
    AsyncCopyArrive {
        /// The barrier: a `Place::Alloc` of a `Shared` 64-bit element.
        bar: Place,
        /// Whether to leave the pending count alone (`.noinc`).
        #[serde(default)]
        noinc: bool,
    },
    /// Close this thread's open [`Stmt::CopyBulkStore`] and [`Stmt::CopyBulkReduce`] copies into one bulk group (`cp.async.bulk.commit_group`). A
    /// commit with no open copy still makes a group. These groups are separate from the [`Stmt::AsyncCommit`] ones.
    BulkCommit,
    /// Wait until at most `pending` of this thread's committed bulk groups are still in flight
    /// (`cp.async.bulk.wait_group`); the older ones have then written their destinations. Another thread that reads
    /// them still needs to be ordered after this wait, by a barrier or a release and acquire. With `read` the wait ends
    /// as soon as the older groups have finished **reading their `Shared` sources** (`cp.async.bulk.wait_group.read`): the
    /// sources may then be written again, but the destinations are not yet written, so they stay off limits and the
    /// groups still need a wait without `read` before the kernel ends.
    BulkWait {
        /// How many of the newest groups may stay in flight.
        pending: u32,
        /// Wait for the source reads only.
        #[serde(default)]
        read: bool,
    },
    /// Ask for `elems` consecutive elements of a global buffer, from `src`, to be brought into the L2 cache
    /// (`cp.async.bulk.prefetch.L2.global`): the 1-D form, with no tensor map (see [`Stmt::PrefetchTensor`] for the tile
    /// form). A hint: it changes no value, completes on nothing and is never a fault, so the interpreter and
    /// `unpopped-cpu-c` run it as nothing. `elems` times the element size is a multiple of 16 bytes, as for
    /// [`Stmt::CopyBulk`]. **Only an NVIDIA emitter lowers it**; emitters for other manufacturers decline it by name.
    PrefetchBulk {
        /// The first element: a place of a readable global buffer.
        src: Place,
        /// How many consecutive elements.
        elems: u32,
    },
    /// Ask for the cache line holding one element of a global buffer to be brought into a cache level
    /// (`prefetch.global.L1`, `prefetch.global.L2`, `prefetch.global.L2::evict_last`, `prefetch.global.L2::evict_normal`; PTX
    /// ISA 9.5 9.7.10.16; ROADMAP U101). A hint: it changes no value and is never a fault, so the interpreter and
    /// `unpopped-cpu-c` run it as nothing. **Only an NVIDIA emitter lowers it**; emitters for other manufacturers decline it by
    /// name. The eviction-priority forms need `sm_80`. Not modelled: the `.L1::32B.valid_addr` form, `prefetchu` and
    /// the tensor-map prefetch (a [`Stmt::PrefetchTensor`] is the tile form).
    Prefetch {
        /// The element whose line is fetched: a place of a readable global buffer.
        src: Place,
        /// The level, with the L2 eviction priority where PTX gives one.
        level: PrefetchLevel,
    },
    /// Call another kernel of the same [`Module`]: `result = callee(args...)`. The callee is a
    /// [`KernelFn`] (PM ruling 2026-11-02 on `docs/options-u3-remainder.md`, R1a); `callee` indexes
    /// [`Module::fns`]. Alone, `check_kernel` refuses it (the callee lives in the module); `check_module` resolves it
    /// (acyclic call graph; a callee holding a `Barrier` called from uniform control only) and `run_module` runs it.
    /// It entered in the 0.41.0 break so that `Stmt` broke downstream once.
    Call {
        /// Index of the callee in the module's functions.
        callee: u32,
        /// The arguments, in the callee's parameter order (`docs/options-u3-calls.md`, Q2).
        args: Vec<CallArg>,
        /// The local that receives the callee's result, if it has one.
        result: Option<u32>,
    },
    /// Call a kernel of the same [`Module`] that returns several values (ROADMAP R5.7 D4b,
    /// `docs/options-d4b-tuple-state-combine.md`, option B): `results = callee(args...)`. The callee's results are
    /// its [`KernelFn::result`] (if any) followed by its [`KernelFn::results`], and `results` names one local per
    /// value, in that order, each declared by this statement. A [`Stmt::Call`] still takes the first value only.
    /// Checked by `check_module`, run by `run_module` and `run_launch_module`.
    CallTuple {
        /// Index of the callee in the module's functions.
        callee: u32,
        /// The arguments, in the callee's parameter order.
        args: Vec<CallArg>,
        /// The locals that receive the callee's values, one per value, in order.
        results: Vec<u32>,
    },
    /// Start a new grid of a module function from inside a running kernel (CUDA dynamic parallelism, CDP2; ROADMAP U49,
    /// `docs/design-device-launch-and-recursion.md`). The launching thread continues at once: **there is no statement that
    /// waits for the child grid** (CDP2 has none), and the parent never sees the child's writes except through a
    /// [`LaunchStream::Tail`] grid. The child sees global memory only: its buffer arguments are the parent's buffers,
    /// distinct from one another, and no `Shared` or `Private` storage is passed. The parent grid completes only after
    /// every grid it launched has. `run_launch_module` runs it.
    ///
    /// **CUDA only:** NVIDIA CUDA targets may lower this.
    /// **Emitters for other targets must decline it by name.**
    LaunchGrid {
        /// Index of the launched kernel in [`Module::fns`]. It declares no launch of its own and no result.
        callee: u32,
        /// Blocks per axis (x, y, z), integer values read by the launching thread; each must be at least 1.
        grid: [ScalarExpr; 3],
        /// Threads per block, per axis.
        block: [u32; 3],
        /// Which stream orders this grid.
        stream: LaunchStream,
        /// The arguments, in the callee's parameter order: scalars by value, and the parent's buffer parameters.
        args: Vec<CallArg>,
    },
    /// Call the opaque [`ExternDecl`] `decl` of the module (ROADMAP U11; `docs/options-u11-extern-and-inline-asm.md`):
    /// `results = decl(args...)`. A statement, not an expression, because an effectful call has an order. The
    /// declaration states the effects (`pure`, `sync`, `volatile`), which the checker holds it to and which every
    /// pass honours: a call is opaque, never fused across, and a `sync` call is a barrier site like a `Barrier`.
    /// `check_kernel` alone refuses it (the declaration lives in the module); `check_module` resolves it. The
    /// oracle and `unpopped-cpu-c` run the declaration's `reference` kernel in its place and refuse when it has none.
    ExternCall {
        /// Index of the declaration in [`Module::externs`].
        decl: u32,
        /// The scalar arguments, in the declaration's parameter order.
        args: Vec<ScalarExpr>,
        /// The locals that receive the results, one per declared result, declared by this statement.
        results: Vec<u32>,
        /// The memory operands, in the declaration's [`ExternDecl::mem`] order: a [`Place`] each, which the call reads
        /// or writes as the declaration says (ROADMAP U11, Triton 65). A place, never a view value: a view stays
        /// `Place` arithmetic. A [`Place::Alloc`] of a [`MemorySpace::Tensor`] allocation names one tensor-memory cell,
        /// `lane * columns + column`, in a launched kernel: the only way a statement other than the `tcgen05` ones reaches
        /// tensor memory. The oracle and `unpopped-cpu-c` do not run a call that has any (there is no reference to run);
        /// only a target body does, and an emitter for a target with no tensor memory declines it by name.
        #[serde(default)]
        places: Vec<Place>,
    },
    /// Declare `result` as a `U32` mask whose bit `i` is set when lane `i` of the warp is **active at this statement**
    /// (CUDA `__activemask()`, PTX `activemask.b32`). It reads the set and does not wait for any lane, so unlike a
    /// [`Stmt::Collective`] it is legal under divergent control, and lanes on another path are absent from the mask. It
    /// depends on where it stands: a pass must not move it, merge it or hoist it.
    ///
    /// **NVIDIA only:** an NVIDIA emitter prints `__activemask()` itself, never a ballot of a constant true. The reference
    /// interpreter and every other emitter refuse it by name.
    ActiveMask {
        /// The local this statement declares.
        result: u32,
    },
    /// Bind the tile value `tile` ([`KernelFn::tiles`]) to an allocation or to a slice, tile, partition or recast of another
    /// tile ([`crate::kernel_tile_value`]). One bind per tile. Lowered by [`KernelFn::resolve_aggregates`], so the checker and
    /// the interpreter never see it.
    TileBind {
        /// Index into [`KernelFn::tiles`].
        tile: u32,
        /// What it is bound to.
        from: crate::kernel_tile_value::TileFrom,
    },
    /// An elementwise operation over tile values, a register fragment among them: element `i` of `dst` becomes `value`
    /// with [`ScalarExpr::Input`]`(n)` read as element `i` of `args[n]`. Every operand element is read before any element is
    /// written. Lowered by [`KernelFn::resolve_aggregates`] to one scalar load and store per element
    /// ([`crate::kernel_tile_value`]).
    TileMap {
        /// The tile written: an index into [`KernelFn::tiles`].
        dst: u32,
        /// The tiles read, each with the extents of `dst`.
        args: Vec<u32>,
        /// One element's value.
        value: ScalarExpr,
    },
}

/// The device stream a [`Stmt::LaunchGrid`] uses (CUDA Programming Guide v13.5, sections 4.21.2.4 and 5.7.4.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LaunchStream {
    /// The implicit stream: shared by the threads of one block, whose launches into it run in order.
    Null,
    /// No dependency on any earlier launch; only the end of the parent grid waits for it.
    FireAndForget,
    /// The parent grid's tail launch stream: starts after the parent grid and all its other launched work (and theirs)
    /// have completed; two tail launches run one after the other.
    Tail,
}

/// One argument of a [`Stmt::Call`], matched to the callee's parameter of the same position
/// (`docs/options-u3-calls.md`, Q2; PM ruling 2026-11-02). Checked by `check_module` and run by `run_module`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CallArg {
    /// A scalar passed by value to a [`ParamKind::Scalar`] parameter.
    Scalar(ScalarExpr),
    /// The caller's buffer parameter (by index), passed by alias to a [`ParamKind::Buffer`] parameter.
    Buffer(u32),
    /// The caller's allocation (by index into [`KernelFn::allocs`]), passed by alias.
    Alloc(u32),
    /// The caller's set pointer local, passed by value to a [`ParamKind::Pointer`] parameter of the same element type and space.
    Ptr(u32),
    /// A struct passed by value to a [`ParamKind::Struct`] parameter (ROADMAP U23): one expression per field, in the
    /// callee's field order, each of that field's type. Layout only: the callee sees its fields as scalars.
    Struct(Vec<ScalarExpr>),
    /// The caller's [`LocalGroup`] (by index into [`KernelFn::groups`]) passed by value to a [`ParamKind::Struct`] parameter
    /// (ROADMAP U52): each member local, in order, becomes the matching field, so the group's locals must be in scope and match
    /// the parameter's fields in count and element type. Never to a buffer parameter, and an aggregate is never stored to memory.
    Group(u32),
}

/// A set of kernels, any of which may [`Stmt::Call`] another. Checked by `check_module` and run
/// by `run_module` (unlaunched entries) and by `run_launch` (launched).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Module {
    /// The kernels; a call names one by index.
    pub fns: Vec<KernelFn>,
    /// The opaque declarations a [`Stmt::ExternCall`] names, by index.
    #[serde(default)]
    pub externs: Vec<ExternDecl>,
    /// The floating-point defaults of the build that produced this module (see [`ModuleNumerics`]). The default value is
    /// not serialized, so a module without one keeps its text and its revision hash.
    #[serde(default, skip_serializing_if = "ModuleNumerics::is_default")]
    pub numerics: ModuleNumerics,
}

/// The floating-point mode of a build (a compiler-wide setting, not source syntax). **A licence, never a meaning:** `Fast`
/// lets an emitter assume finite inputs and reassociate, and the reference interpreter still computes the strict result.
/// A promise the kernel then breaks is its author's, and the IR carries it as stated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum FpMode {
    /// Strict IEEE 754 behaviour is wanted.
    Precise,
    /// The compiler's own default; nothing is stated.
    #[default]
    Default,
    /// Finite-only and relaxed arithmetic is permitted.
    Fast,
}

/// What a build does with subnormal values of one float width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DenormMode {
    /// Nothing is stated: each operation's own `Numerics` decides.
    #[default]
    Any,
    /// Subnormals are kept. An operation that asks to flush contradicts it, and `check_module` refuses the module.
    Preserve,
    /// Subnormal operands and results are flushed to a same-signed zero, as for an operation's own `ftz`.
    Ftz,
}

/// The module-level floating-point defaults: a build's mode and its denormal mode at each width. It composes with the
/// per-operation `Numerics`: an `f32` operation flushes when its own `ftz` is set, **or** the module's `f32` mode is
/// [`DenormMode::Ftz`], **or** its function is [`KernelFn::fast_math`]. The reference interpreter flushes `f32` only, and
/// refuses [`DenormMode::Ftz`] at `f16` or `f64` by name; `unpopped-cpu-c` ignores the mode and refuses `Ftz` by name; any
/// other emitter is its own lane's to honour or ignore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModuleNumerics {
    /// The floating-point mode.
    pub fp_mode: FpMode,
    /// The denormal mode at `f16`.
    pub f16: DenormMode,
    /// The denormal mode at `f32`.
    pub f32: DenormMode,
    /// The denormal mode at `f64`.
    pub f64: DenormMode,
}

impl ModuleNumerics {
    /// Whether nothing is stated (the value a module without a build setting has).
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// These defaults with the floating-point mode `m`.
    #[must_use]
    pub fn with_fp_mode(mut self, m: FpMode) -> Self {
        self.fp_mode = m;
        self
    }

    /// These defaults with the `f16` denormal mode `m`.
    #[must_use]
    pub fn with_f16(mut self, m: DenormMode) -> Self {
        self.f16 = m;
        self
    }

    /// These defaults with the `f32` denormal mode `m`.
    #[must_use]
    pub fn with_f32(mut self, m: DenormMode) -> Self {
        self.f32 = m;
        self
    }

    /// These defaults with the `f64` denormal mode `m`.
    #[must_use]
    pub fn with_f64(mut self, m: DenormMode) -> Self {
        self.f64 = m;
        self
    }

    /// Whether any width is [`DenormMode::Ftz`].
    #[must_use]
    pub fn flushes_any(&self) -> bool {
        [self.f16, self.f32, self.f64].contains(&DenormMode::Ftz)
    }
}

impl Module {
    /// A module of `fns` with no extern declarations.
    #[must_use]
    pub fn new(fns: Vec<KernelFn>) -> Self {
        Self {
            fns,
            externs: Vec::new(),
            numerics: ModuleNumerics::default(),
        }
    }

    /// This module with the build defaults `numerics`.
    #[must_use]
    pub fn with_numerics(mut self, numerics: ModuleNumerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// This module with the extern declarations `externs`.
    #[must_use]
    pub fn with_externs(mut self, externs: Vec<ExternDecl>) -> Self {
        self.externs = externs;
        self
    }
}

/// What an opaque call is allowed to do, **declared** by whoever writes it (Unpopped cannot look inside asm). The
/// checker holds a declaration to its own words (`check_module`): `pure` excludes everything else, `sync` makes a
/// call a barrier site, and a call that is not `pure` has results that may differ between threads.
///
/// `reads` and `writes` are the memory spaces the call may read and write through its [`ExternDecl::mem`] operands:
/// each operand that reads needs `reads` non-empty, each that writes needs `writes` non-empty, a space the operand's
/// place is in must be listed, and a `pure` call has no operands and no spaces.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Effects {
    /// No effect at all: the call may be reordered, duplicated or dropped if its results are unused.
    pub pure: bool,
    /// Memory spaces it may read through a memory operand.
    pub reads: Vec<MemorySpace>,
    /// Memory spaces it may write through a memory operand.
    pub writes: Vec<MemorySpace>,
    /// A rendezvous at this scope: the call is a barrier site, reached in uniform control by the whole group.
    pub sync: Option<Scope>,
    /// Must not be moved or removed (CUDA `asm volatile`).
    pub volatile: bool,
}

impl Effects {
    /// A pure call.
    #[must_use]
    pub fn pure() -> Self {
        Self {
            pure: true,
            ..Self::default()
        }
    }

    /// A call with an effect Unpopped does not model: not pure, never removed or moved.
    #[must_use]
    pub fn opaque() -> Self {
        Self {
            volatile: true,
            ..Self::default()
        }
    }

    /// This call also rendezvouses at `scope`.
    #[must_use]
    pub fn with_sync(mut self, scope: Scope) -> Self {
        self.sync = Some(scope);
        self
    }
}

/// The text of one target's body of an [`ExternDecl`]. Unpopped never parses it and cannot check it is correct:
/// only its shape (`check_module`) and, on a device leg, its result against the declaration's `reference`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BodyText {
    /// Inline assembly (PTX, SPIR-V asm, AMDGCN). Operands are `{0}`, `{1}`, ... : the parameters first, then the
    /// results.
    Asm {
        /// The template.
        template: String,
        /// The target's constraint string (`"=r,r"`), opaque.
        constraints: String,
    },
    /// A symbol of a library the target links (libdevice, ocml, a linked object).
    Symbol {
        /// The library.
        library: String,
        /// The symbol.
        symbol: String,
    },
}

/// A body for one target. `target` is the backend's own name (`"cuda-ptx"`, `"spirv"`); a target nobody has is never used.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TargetBody {
    /// The target's key.
    pub target: String,
    /// The body.
    pub body: BodyText,
}

impl TargetBody {
    /// A body for `target`.
    #[must_use]
    pub fn new(target: impl Into<String>, body: BodyText) -> Self {
        Self {
            target: target.into(),
            body,
        }
    }
}

/// How a call uses one memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MemAccess {
    /// It reads the element.
    Read,
    /// It writes the element.
    Write,
    /// It reads and writes the element.
    ReadWrite,
}

impl MemAccess {
    /// Whether the call reads through it.
    #[must_use]
    pub const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// Whether the call writes through it.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// A memory operand of an [`ExternDecl`]: the element type of the [`Place`] a call passes, and what the call does with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MemOperand {
    /// The element type of the place.
    #[serde(with = "crate::text::ek")]
    pub elem: ElementKind,
    /// What the call does with it.
    pub access: MemAccess,
}

impl MemOperand {
    /// An operand of element type `elem` used as `access`.
    #[must_use]
    pub const fn new(elem: ElementKind, access: MemAccess) -> Self {
        Self { elem, access }
    }
}

/// An opaque function the IR cannot express (ROADMAP U11): typed scalar parameters and results, declared
/// [`Effects`], a body per target, and optionally a `reference` kernel that says what it computes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExternDecl {
    /// For diagnostics.
    pub name: String,
    /// The scalar parameter types.
    #[serde(with = "crate::text::ek_vec")]
    pub params: Vec<ElementKind>,
    /// The result types (none, one, or a tuple).
    #[serde(with = "crate::text::ek_vec")]
    pub results: Vec<ElementKind>,
    /// What it may do.
    pub effects: Effects,
    /// The memory operands, after the scalar parameters: a `Place` each at the call, with the element type and the
    /// access declared here. In an asm template they are `{N}` after the parameters and before the results.
    #[serde(default)]
    pub mem: Vec<MemOperand>,
    /// One body per target, at most one each.
    pub bodies: Vec<TargetBody>,
    /// Index into [`Module::fns`] of a plain kernel with this signature, run by the oracle and cpu-c in place of
    /// the bodies. Only the device leg shows that a body means what its reference means.
    pub reference: Option<u32>,
}

impl ExternDecl {
    /// A declaration with no body and no reference.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        params: Vec<ElementKind>,
        results: Vec<ElementKind>,
        effects: Effects,
    ) -> Self {
        Self {
            name: name.into(),
            params,
            results,
            effects,
            mem: Vec::new(),
            bodies: Vec::new(),
            reference: None,
        }
    }

    /// This declaration with one more memory operand.
    #[must_use]
    pub fn with_mem(mut self, operand: MemOperand) -> Self {
        self.mem.push(operand);
        self
    }

    /// This declaration with a body for one more target.
    #[must_use]
    pub fn with_body(mut self, body: TargetBody) -> Self {
        self.bodies.push(body);
        self
    }

    /// This declaration with the reference kernel `fn_index`.
    #[must_use]
    pub fn with_reference(mut self, fn_index: u32) -> Self {
        self.reference = Some(fn_index);
        self
    }
}

/// Which barrier a [`Stmt::Barrier`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BarrierKind {
    /// Every thread of the scope arrives, then every thread leaves.
    Full,
    /// `bar.sync id, count`: a barrier of a `Block` that `count` threads (any subset of the block, whole warps) arrive at
    /// and wait for; `id` is 0 to 15 and names the barrier, so subsets use different ids. Threads that disagree on
    /// `count` are `KernelTrap::BarrierMismatch`. Unlike [`BarrierKind::Full`] it may sit under thread-dependent control:
    /// the participants are whoever reach it. Every arrival is release-ordered before every later wait on the barrier.
    Named {
        /// Which barrier, 0 to 15.
        id: u32,
        /// A count of arriving threads; threads that disagree on it trap (`KernelTrap::BarrierMismatch`).
        count: u32,
    },
    /// `bar.arrive id, count`: arrive at the named barrier without waiting (a producer signalling a consumer that waits
    /// with [`BarrierKind::Named`]). It counts toward the same `count`.
    NamedArrive {
        /// Which barrier, 0 to 15.
        id: u32,
        /// A count of arriving threads; threads that disagree on it trap (`KernelTrap::BarrierMismatch`).
        count: u32,
    },
    /// `barrier.cluster.arrive`: mark this thread's arrival at the cluster's barrier without waiting for the other blocks.
    /// `Cluster` scope only, in a launch that names cluster dimensions. Each one is followed, later in the same block of
    /// statements, by one [`BarrierKind::ClusterWait`], with no other cross-block synchronization and no way out
    /// between them. Both sit under control that every thread of the cluster takes alike.
    ///
    /// **NVIDIA only:** only an NVIDIA emitter lowers it. The reference interpreter and every other emitter refuse it by
    /// name.
    ClusterArrive {
        /// `.relaxed`: the arrival orders none of this thread's earlier memory accesses. Otherwise it is a release.
        relaxed: bool,
    },
    /// `barrier.cluster.wait`: wait until every thread of the cluster has arrived; an acquire. The other half of
    /// [`BarrierKind::ClusterArrive`], and NVIDIA only as it is.
    ClusterWait,
}

/// Which [`Stmt::Collective`] (ROADMAP U5 P5). **Shapes only** until the semantics lands.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CollectiveKind {
    /// Each lane receives the value of another lane of the scope, named by `operand` under `mode`
    /// (`Idx`: the lane index, `Up`/`Down`: the distance, `Xor`: the lane mask).
    ///
    /// **Edge rules (the IR defines them; an emitter must SPELL them, never inherit a device's, and is device-tested at the edge
    /// lanes or declines by name; `docs/design-kernel-collectives-edges.md`).** For `n` lanes numbered `0..n`: `Idx` reads lane
    /// `operand mod n` (a Euclidean remainder, so an `operand` of `n` reads lane 0 and `-1` reads lane `n - 1`; **design**, the
    /// portable defined rule: PTX `shfl.sync.idx` takes `b[4:0]`, which is the same only when `n` is 32). `Up` reads lane
    /// `i - operand`, `Down` lane `i + operand` and `Xor` lane `i ^ operand`; **when that lane is outside `0..n` the lane reads its
    /// OWN value**, including `operand == 0` (every lane reads itself) and `operand >= n` for `Up`/`Down` (every lane reads
    /// itself). This is **inherited from CUDA, with its source**: PTX ISA 9.5, section 9.7.10.6 `shfl.sync` ("If the computed
    /// source lane index j is in range, the thread will copy the input operand a from lane j into its own destination register d;
    /// otherwise, the thread will simply copy its own input a to destination d", and `if (!pval) j = lane`), taken for a clamp
    /// that equals the scope's size. The targets leave these cases undefined or indeterminate (WGSL out-of-range sources
    /// indeterminate, HLSL has no up/down/xor intrinsic: vulkane's `docs/design/506-subgroup-collectives.md`).
    Shuffle {
        /// How `operand` names the source lane.
        mode: ShuffleMode,
        /// The lane index, distance or mask.
        operand: ScalarExpr,
    },
    /// A predicate over the scope's contributed values. `Ballot` is a `U32` whose bit `i` is lane `i`'s predicate, so it is defined for
    /// up to **32 lanes** and a scope of more is a typed oracle trap (**design**: the result is a `U32`; PTX ISA 9.5
    /// `vote.sync.ballot.b32` is also a `.b32` mask of the warp's 32 lanes).
    Vote(VoteKind),
    /// Each lane receives a `U32` mask whose bit `i` is set when lane `i`'s value is **bit-for-bit equal** to this lane's (a
    /// float compares by its bit pattern, so `NaN` matches an identical `NaN` and `0.0` does not match `-0.0`). A
    /// **Subgroup** operation of up to 32 lanes, as `Ballot` (a Block is refused, a larger scope is a typed oracle trap).
    /// Source: PTX ISA, `match.any.sync.type` ("the mask of threads whose operand `a` equals this thread's"); CUDA
    /// `__match_any_sync`.
    MatchAny,
    /// Each lane receives a `U32` mask of **all** the scope's lanes (bit `i` for lane `i`) when every lane's value is
    /// bit-for-bit equal, and `0` otherwise (so "all equal" is `mask != 0`). A **Subgroup** operation of up to 32 lanes, as
    /// [`Self::MatchAny`]. Source: PTX ISA, `match.all.sync.type`; CUDA `__match_all_sync`.
    ///
    /// **NVIDIA only:** only an NVIDIA emitter lowers it. The reference interpreter and every other emitter refuse it by
    /// name, with no emulation.
    MatchAll,
    /// PTX `movmatrix.sync.aligned.m8n8.trans.b16` (CUDA `__movmatrix_sync`): transpose an 8 by 8 matrix of 16-bit
    /// elements held across the 32 lanes of a warp. Lane `L` contributes a `U32` holding row `L / 4`, columns
    /// `2 * (L % 4)` (low half) and `2 * (L % 4) + 1` (high half); it receives column `L / 4`, rows `2 * (L % 4)`
    /// (low half) and `2 * (L % 4) + 1` (high half). A **Subgroup** operation of exactly 32 lanes: any other count is a
    /// typed oracle trap. Source: PTX ISA 9.5, section 9.7.16.5.17 and its two fragment figures.
    ///
    /// **NVIDIA only:** of the emitters, only an NVIDIA one lowers it.
    TransposeM8N8,
    /// **A comparison sort of one value per thread** (union row CUDA 35, a block sort): the thread of rank `i` in the scope
    /// receives the `i`-th value in `order`. A float NaN compares greater than every other value, `-0.0` equals `0.0`, and
    /// equal keys keep lane order (the sort is stable). A `Block` or `Subgroup` collective.
    ///
    /// **NVIDIA only:** of the emitters, only an NVIDIA one lowers it, as a merge sort.
    Sort {
        /// Ascending or descending.
        order: crate::ir::SortOrder,
    },
    /// Every lane receives the fold of the scope's values under `op`.
    Reduce(ReduceOp),
    /// Every lane receives the prefix fold up to itself (before itself when `exclusive`).
    Scan {
        /// The fold.
        op: ReduceOp,
        /// Whether the lane's own value is left out.
        exclusive: bool,
    },
    /// Every lane receives the value of lane `lane`.
    Broadcast {
        /// The source lane.
        lane: ScalarExpr,
    },
    /// Every lane receives the fold of the scope's values under a **user combine function**: the function `combine`
    /// of the [`Module`] (`fns[combine]`), a plain function `(a: T, b: T) -> T` over the collective's value type, with
    /// no barrier (ROADMAP R5.7 D4; PM ruling 2026-11-09: the custom combine stays at the kernel layer, as a callee).
    /// The oracle folds left to right in lane order. The author asserts the function is **associative**, which lets
    /// a device reassociate it (a shuffle tree); a float combine is therefore compared within a tolerance, not bytes.
    /// It needs a module: `check_kernel` alone refuses it, `check_module` resolves the function.
    ReduceWith {
        /// Index of the combine function in [`Module::fns`].
        combine: u32,
    },
    /// Every lane receives the prefix fold up to itself (inclusive) under the combine function `combine`; see
    /// [`Self::ReduceWith`]. There is no exclusive form: a user combine has no identity to hand lane 0.
    ScanWith {
        /// Index of the combine function in [`Module::fns`].
        combine: u32,
    },
}

/// How a shuffle names its source lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ShuffleMode {
    /// The lane with this index.
    Idx,
    /// The lane this far below.
    Up,
    /// The lane this far above.
    Down,
    /// The lane whose index is this lane's index xor the mask.
    Xor,
}

/// The predicate of a vote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum VoteKind {
    /// Every lane's value is non-zero.
    All,
    /// Some lane's value is non-zero.
    Any,
    /// A mask with bit `i` set when lane `i`'s value is non-zero.
    Ballot,
    /// Every lane's predicate (is the value non-zero) is the same: all true or all false. Source: PTX ISA, `vote.sync.uni.pred`
    /// ("true if source predicate has the same value in all active threads"); the result is `1` or `0` (a `U32`) like `All`/`Any`.
    Uniform,
    /// One 32-bit word of a ballot wider than 32 lanes (HLSL `WaveActiveBallot` returns four): bit `i` of word `w` is set
    /// when lane `32 * w + i`'s value is non-zero, and a bit with no such lane is `0`. `w` is `0..=3`. A **Subgroup**
    /// operation.
    ///
    /// **NVIDIA only**, as [`CollectiveKind::MatchAll`]: the reference interpreter and every other emitter refuse it by
    /// name.
    BallotWord(u8),
}

/// The memory order of an atomic or a fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MemoryOrder {
    /// No ordering of other accesses.
    Relaxed,
    /// Later accesses cannot move before this one.
    Acquire,
    /// Earlier accesses cannot move after this one.
    Release,
    /// Both.
    AcqRel,
    /// A single total order of all such operations.
    SeqCst,
}

impl Stmt {
    /// A full barrier of `scope` (the only kind there is).
    #[must_use]
    pub fn barrier(scope: Scope) -> Self {
        Stmt::Barrier {
            scope,
            kind: BarrierKind::Full,
        }
    }

    /// A relaxed, device-scope atomic that does not return the old value: the form 0.40 had.
    #[must_use]
    pub fn atomic_rmw(op: AtomicOp, place: Place, value: ScalarExpr) -> Self {
        Stmt::AtomicRmw {
            op,
            place,
            value,
            old: None,
            order: MemoryOrder::Relaxed,
            scope: Scope::Device,
        }
    }
}

/// What a [`Stmt::TileShape`] computes. An `axis` is 0 for rows and 1 for columns; `a` and `b` are tiles (indices into
/// [`KernelFn::allocs`]); `d[r][c]` is the element of row `r`, column `c` of the written tile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum TileShapeOp {
    /// The block of `a` that starts at row `origin[0]`, column `origin[1]`: `d[r][c] = a[origin[0] + r][origin[1] + c]`.
    /// The block, of `d`'s shape, lies inside `a`.
    Slice {
        /// The tile read.
        a: u32,
        /// The row and column of `a` the block starts at.
        origin: [u32; 2],
    },
    /// `a` followed by `b` along `axis`; their other sides are `d`'s.
    Concat {
        /// The first part.
        a: u32,
        /// The second part.
        b: u32,
        /// 0 or 1.
        axis: u8,
    },
    /// `a` and `b`, of one shape, taken alternately along `axis`: on axis 0, row `2i` of `d` is row `i` of `a` and row
    /// `2i + 1` is row `i` of `b`; on axis 1 the same for columns.
    Interleave {
        /// The even positions.
        a: u32,
        /// The odd positions.
        b: u32,
        /// 0 or 1.
        axis: u8,
    },
    /// `a`, of `d`'s shape, in reverse order along `axis`.
    Flip {
        /// The tile read.
        a: u32,
        /// 0 or 1.
        axis: u8,
    },
    /// The elements of `a`, which has `d`'s element count, in row-major order.
    Reshape {
        /// The tile read.
        a: u32,
    },
    /// Elements of `a` picked along `axis` by the positions in the tile `index`: on axis 1, `d[r][c] = a[r][index[r][c]]`,
    /// and on axis 0, `d[r][c] = a[index[r][c]][c]`. `index` is an `I32` tile of `d`'s shape and holder, and `a` has `d`'s
    /// length on the other axis. A position outside `a` traps (`KernelTrap::AllocOutOfBounds`).
    Gather {
        /// The tile read.
        a: u32,
        /// The tile of positions.
        index: u32,
        /// 0 or 1.
        axis: u8,
    },
    /// `start + i * step` at row-major position `i`, wrapping at 32 bits. `d` is an `I32` tile, and `start` and `step`
    /// are `I32` values.
    Arange {
        /// The element at position 0.
        start: ScalarExpr,
        /// The difference between two neighbouring positions.
        step: ScalarExpr,
    },
}

/// The combine of a [`Stmt::AtomicRmw`]. `Add`, `Max`, `Min`, `And`, `Or` and `Xor` are associative and
/// commutative on integers, so the final value does not depend on the order the threads issue them
/// (the old value, if requested, still does); `Exchange` is not, so even its final value does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AtomicOp {
    /// `old + value`, wrapping at the element width.
    Add,
    /// An `F32` [`AtomicOp::Add`] with **flush to zero** (PTX `atom.add.f32` without `.noftz`, which flushes on global
    /// memory): a subnormal element and a subnormal operand are read as same-signed zeros, and a subnormal sum is written as
    /// one. Admitted on a buffer element (`Place::Logical`) of `F32` only. An emitter that cannot honour it **declines by
    /// name**; it never spells the plain `Add`.
    AddFtz,
    /// The larger of the two. On `F16`, `Bf16`, `F32` and `F64` it is [`BinaryOp::Max`](crate::ir::BinaryOp::Max) of the
    /// old value and the operand: NaN-propagating (the old value's NaN if both are), and the old value is kept on a tie,
    /// `-0.0` against `+0.0` included, so which zero or NaN is left can depend on the order of the threads. A native
    /// `maxNum` atomic drops a NaN instead: an emitter whose target has no atomic with this rule writes a
    /// compare-and-swap loop or declines.
    Max,
    /// The smaller of the two; on floating-point elements, [`BinaryOp::Min`](crate::ir::BinaryOp::Min) with the rules on
    /// [`AtomicOp::Max`].
    Min,
    /// `old & value` (integers).
    And,
    /// `old | value` (integers).
    Or,
    /// `old ^ value` (integers).
    Xor,
    /// Store `value`; the old value is what was there (integers, `F32`, `F64`: the bits move unchanged).
    Exchange,
    /// Wrapping increment: `old >= value ? 0 : old + 1` (`U32` only). Not commutative, so even the final value depends on the
    /// order of the threads. Source: CUDA C++ Programming Guide, `atomicInc`; PTX ISA `atom.inc.u32`.
    Inc,
    /// Wrapping decrement: `(old == 0 || old > value) ? value : old - 1` (`U32` only). Not commutative. Source: CUDA C++
    /// Programming Guide, `atomicDec`; PTX ISA `atom.dec.u32`.
    Dec,
}

/// A kernel: the program of one logical thread.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct KernelFn {
    /// Name, for diagnostics.
    pub name: String,
    /// The dtype of the untyped leaves (`Const`), the role the plan dtype plays for an `OpDef`.
    #[serde(with = "crate::text::ek")]
    pub compute: ElementKind,
    /// Parameters, indexed by [`Place::Logical::buffer`].
    pub params: Vec<Param>,
    /// Declared type of every local id (`Local(i)`, `Let { local: i }`, ...).
    pub locals: Vec<LocalDecl>,
    /// The program.
    pub body: Block,
    /// The launch geometry; `None` is one logical thread (the whole of U2).
    #[serde(default)]
    pub launch: Option<LaunchShape>,
    /// Arrays in memory spaces, indexed by [`Place::Alloc::alloc`].
    #[serde(default)]
    pub allocs: Vec<AllocDecl>,
    /// The local whose value a [`Stmt::Call`] of this function receives: its value at `Return` or at the
    /// end of the body. `None` for a kernel and for a callee with no result. Shape only (0.41.4).
    #[serde(default)]
    pub result: Option<u32>,
    /// The locals that carry the values after [`Self::result`] when a [`Stmt::CallTuple`] calls this function: a
    /// function that returns `(a, b)` has `result = a` and `results = [b]`. Empty for every function that returns at
    /// most one value (R5.7 D4b).
    #[serde(default)]
    pub results: Vec<u32>,
    /// How the kernel is to be run (ROADMAP S2, `docs/design-tile-and-schedule-plan.md` section 3): the tile hierarchy, stage count,
    /// work division, epilogue and cluster shape. Never what it computes: the oracle ignores it. An emitter **honours** every field
    /// the spec sets or **declines it by name** ([`crate::schedule::ScheduleSpec::set_fields`]), never silently ignoring one;
    /// `unpopped-cpu-c` honours none. `check_kernel` checks the spec ([`crate::schedule::check_schedule`]). The carrier gives
    /// `WorkDivision::StreamK` and `Persistent` no meaning beyond their names: a kernel that divides its work by stream-K
    /// reads its share with [`Stmt::StreamKShare`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Box<ScheduleSpec>>,
    /// Scalar parameters whose value is fixed when the kernel is built (a specialization constant), not passed at launch.
    /// Empty for every kernel that has none; an empty list is not serialized, so a kernel without one keeps its text and its
    /// revision hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spec_consts: Vec<SpecConst>,
    /// The **fast-math** reading of this function's `f32` arithmetic (ROADMAP U55; CUDA `-use_fast_math`). When set, every
    /// `Add`, `Sub`, `Mul`, `Div`, `Fma`, `Sqrt`, `Rsqrt`, `Recip`, `Exp2`, `Log2`, `Cos`, `Sin` and `Tan` node with `f32`
    /// operands and no `Qualified` of its own is read as `Qualified` with `ftz`, and with `approx` where the operation
    /// takes it. It is also a licence to fuse `a * b + c`, which the interpreter does not use. Nothing else changes:
    /// `f32s`, other types, comparisons, `min`/`max`, conversions, atomics and matrix statements read as before. An
    /// emitter that cannot honour it **declines the kernel by name**. `false` is not serialized, so a kernel without it
    /// keeps its text and its revision hash.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fast_math: bool,
    /// The buffer parameters declared **`restrict`** (ROADMAP U55; CUDA `__restrict__`): the storage a listed parameter is
    /// bound to is reached through that parameter only. The fact is checked where the binding is made: the interpreter
    /// refuses a launch whose pointer array names a listed parameter ([`KernelTrap::RestrictAliased`]). Accesses are not
    /// checked, and a callee's list is not checked against what a `Call` passes. An emitter may ignore the fact, which only
    /// permits more. An empty list is not serialized.
    ///
    /// [`KernelTrap::RestrictAliased`]: crate::oracle::kernel_eval::KernelTrap::RestrictAliased
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restrict_params: Vec<u32>,
    /// The function asks not to be inlined at its calls (CUDA `__noinline__`, ROADMAP U55). A hint about code generation:
    /// it changes no result, and a target that cannot say it may ignore it. `false` is not serialized.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_inline: bool,
    /// Sets of scalar locals that together form a struct, an optional or a tagged enum value (ROADMAP U52, PM Q7 ruled A,
    /// `docs/options-u52-aggregate-locals.md`, shape A2). Vocabulary only: each member is still an ordinary scalar local, so
    /// the oracle and every expression see scalars; the group says what an emitter may reassemble and what [`CallArg::Group`]
    /// passes. Empty for every kernel that has none; an empty list is not serialized, so a kernel without one keeps its text and
    /// its revision hash. An emitter that cannot reassemble a group **declines the kernel by name**, never drops a local.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<LocalGroup>,
    /// Sub-tiles of allocations, read and written through [`Place::View`] ([`crate::kernel_view`]). Empty for every kernel
    /// that has none; an empty list is not serialized.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<crate::kernel_view::ViewDecl>,
    /// Tile values: a tile's element type, memory space and layout ([`crate::kernel_tile`], the tile value plan). Declarations only:
    /// no statement reads or writes a tile yet, so the oracle and every emitter pass them by. Empty for every kernel that has
    /// none; an empty list is not serialized, so a kernel keeps its text and its revision hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiles: Vec<crate::kernel_tile::TileDecl>,
    /// Tiled copy objects, partitioned by [`crate::kernel_tile_value::TileFrom::CopyPartition`]. Empty for every kernel
    /// written before them, which keeps its text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiled_copies: Vec<crate::kernel_tile::TiledCopyDecl>,
    /// Tiled MMA objects, partitioned by [`crate::kernel_tile_value::TileFrom::MmaPartition`]. Empty likewise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiled_mmas: Vec<crate::kernel_tile::TiledMmaDecl>,
    /// The pointer arrays (locals declared with [`LocalDecl::pointer_array`]) that live in `Shared` memory, one per block, instead of
    /// one per thread: every thread of the block reads and writes the same elements, and an unordered pair of accesses (a write and
    /// another access) is a data race, as for any other `Shared` element (ROADMAP U19, `docs/design-pointer-group.md` piece 4a).
    /// The array's element states its space (`Global` or `Constant`, never `Generic`); a stored pointer names a buffer or a `Shared`
    /// or `Constant` allocation (never `Private`). Only the entry function may use one; no access other than `StorePtr` and
    /// [`PtrExpr::Element`] names it, and no pass changes a base. Empty for every kernel that has none; an empty list is not serialized.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_pointer_arrays: Vec<u32>,
    /// How many activations of this function one thread may have at once (`Some` is what lets the function lie on a cycle
    /// of the call graph; ROADMAP U49, `docs/design-bounded-recursion.md`). A call past it traps `DepthExceeded`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<u32>,
    /// The program model the kernel is written in (ROADMAP U65, `docs/options-u65-block-spmd.md` option A). A declaration
    /// only: the one value today is [`ProgramModel::ThreadSpmd`], the thread layer every kernel is written in, and it is not
    /// serialized, so a kernel keeps its text and its revision hash. Nothing lowers from another model yet.
    #[serde(default, skip_serializing_if = "ProgramModel::is_thread_spmd")]
    pub program_model: ProgramModel,
}

/// The program model a [`KernelFn`] is written in (ROADMAP U65). The one value is the model the kernel layer has always
/// had; a block-level model (`BlockSpmd`) is a separate value that is added with its own lowering, after its read
/// (`docs/options-u65-block-spmd.md` option B).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProgramModel {
    /// The program is one thread's: it reads `threadIdx` and the grid.
    #[default]
    ThreadSpmd,
}

impl ProgramModel {
    /// Whether this is the default, which is not serialized.
    #[must_use]
    pub fn is_thread_spmd(&self) -> bool {
        matches!(self, Self::ThreadSpmd)
    }
}

/// The value a [`SpecConst`] takes when nothing overrides it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SpecValue {
    /// For an integer scalar parameter.
    Int(i128),
    /// For a floating-point scalar parameter.
    Float(f64),
}

/// A scalar parameter that is a specialization constant: the program is built for one value of it, so it is not among the
/// launch arguments. The oracle binds the default; an emitter either bakes the default into the program or declines by name.
/// Vocabulary only: this adds no statement and no expression, the parameter is read as its local like any other scalar.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpecConst {
    /// Index into [`KernelFn::params`] of a [`ParamKind::Scalar`] parameter.
    pub param: u32,
    /// Its value.
    pub default: SpecValue,
}

impl SpecConst {
    /// A specialization constant for the scalar parameter `param`.
    #[must_use]
    pub fn new(param: u32, default: SpecValue) -> Self {
        Self { param, default }
    }
}

/// What a [`LocalGroup`] is, and so how many locals it has and what they hold (`check_kernel` enforces each shape).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum GroupKind {
    /// A struct: one local per field, in field order; `field_names` names them (distinct, non-empty).
    Struct {
        /// The field names, one per local.
        field_names: Vec<String>,
    },
    /// An optional value: exactly two locals, a `U8` flag (0 = absent, 1 = present) then the value.
    Optional,
    /// A tagged enum: a `U32` tag local, then the payload slots (each variant's payload is a prefix of them); `variant_names`
    /// names the variants by tag value (distinct, non-empty, at least one). The value of a slot the tag does not select is
    /// **unspecified and never relied on** (the oracle leaves it as it was).
    Enum {
        /// The variant names, by tag value.
        variant_names: Vec<String>,
    },
    /// A struct with at least one field that is itself an aggregate (a struct, an optional, an enum or another nested
    /// struct). The group's [`LocalGroup::locals`] stay the **leaf** locals, flattened in field order, so
    /// [`CallArg::Group`] passes them as for any group.
    Nested {
        /// The fields in order; names are distinct and non-empty.
        fields: Vec<GroupField>,
    },
}

/// One field of a [`GroupKind::Nested`] struct: a single local, or an aggregate over several consecutive ones.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GroupField {
    /// The field's name.
    pub name: String,
    /// `None` for a scalar field (one local); `Some` for an aggregate field.
    pub inner: Option<InnerGroup>,
}

/// The shape of an aggregate field: its kind and how many of the group's locals it covers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InnerGroup {
    /// What the field is.
    pub kind: Box<GroupKind>,
    /// How many consecutive leaf locals it covers.
    pub locals: u32,
}

impl GroupField {
    /// A field of one local.
    #[must_use]
    pub fn scalar(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            inner: None,
        }
    }

    /// A field that is an aggregate of `kind` over the next `locals` leaf locals.
    #[must_use]
    pub fn aggregate(name: impl Into<String>, kind: GroupKind, locals: u32) -> Self {
        Self {
            name: name.into(),
            inner: Some(InnerGroup {
                kind: Box::new(kind),
                locals,
            }),
        }
    }
}

/// A set of a kernel's scalar locals that form one aggregate value (ROADMAP U52, shape A2). See [`KernelFn::groups`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LocalGroup {
    /// The group's name (non-empty): what an emitter calls the reassembled value.
    pub name: String,
    /// What it is.
    pub kind: GroupKind,
    /// The member locals (indexes into [`KernelFn::locals`]), in the order the kind defines; a local is in at most one group.
    pub locals: Vec<u32>,
}

impl LocalGroup {
    /// A group named `name` of `kind` over `locals`.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: GroupKind, locals: Vec<u32>) -> Self {
        Self {
            name: name.into(),
            kind,
            locals,
        }
    }
}

/// One pointer a function receives from its caller: a [`ParamKind::Pointer`] or a pointer [`StructField`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PointerSlot {
    /// The slot the pointer's memory is named by: the parameter index for a pointer parameter, else
    /// `params.len()` plus the field's place among the pointer fields (parameters in order, then fields in order).
    pub slot: u32,
    /// The parameter it comes in.
    pub param: u32,
    /// The field of that struct parameter (`None` for a pointer parameter).
    pub field: Option<u32>,
    /// The pointer local.
    pub local: u32,
    /// Element type of the pointee.
    pub elem: ElementKind,
    /// The stated space.
    pub space: MemorySpace,
    /// What the callee may do through it.
    pub role: BufferRole,
}

impl KernelFn {
    /// Every pointer this function receives from its caller, by slot (see [`PointerSlot`]).
    pub(crate) fn pointer_slots(&self) -> Vec<PointerSlot> {
        let mut out = Vec::new();
        let mut extra = self.params.len() as u32;
        for (i, p) in self.params.iter().enumerate() {
            match &p.kind {
                ParamKind::Pointer {
                    elem,
                    space,
                    role,
                    local,
                } => out.push(PointerSlot {
                    slot: i as u32,
                    param: i as u32,
                    field: None,
                    local: *local,
                    elem: *elem,
                    space: *space,
                    role: *role,
                }),
                ParamKind::Struct { fields } => {
                    for (j, f) in fields.iter().enumerate() {
                        if let Some((space, role)) = f.pointer {
                            out.push(PointerSlot {
                                slot: extra,
                                param: i as u32,
                                field: Some(j as u32),
                                local: f.local,
                                elem: f.ty,
                                space,
                                role,
                            });
                            extra += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Where the integer `local` comes from as a launch argument: `(parameter index, field index, type)`. A scalar
    /// parameter has no field index; a struct parameter's field has `Some`. `None` when no parameter binds `local`.
    #[must_use]
    pub(crate) fn argument_of_local(
        &self,
        local: u32,
    ) -> Option<(usize, Option<usize>, ElementKind)> {
        self.params
            .iter()
            .enumerate()
            .find_map(|(i, p)| match &p.kind {
                ParamKind::Scalar { ty, local: l } if *l == local => Some((i, None, *ty)),
                ParamKind::Struct { fields } => fields
                    .iter()
                    .position(|f| f.local == local)
                    .map(|j| (i, Some(j), fields[j].ty)),
                _ => None,
            })
    }

    /// Build a kernel.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        compute: ElementKind,
        params: Vec<Param>,
        locals: Vec<LocalDecl>,
        body: Block,
    ) -> Self {
        Self {
            name: name.into(),
            compute,
            params,
            locals,
            body,
            launch: None,
            allocs: Vec::new(),
            result: None,
            results: Vec::new(),
            schedule: None,
            spec_consts: Vec::new(),
            fast_math: false,
            restrict_params: Vec::new(),
            no_inline: false,
            groups: Vec::new(),
            views: Vec::new(),
            tiles: Vec::new(),
            tiled_copies: Vec::new(),
            tiled_mmas: Vec::new(),
            shared_pointer_arrays: Vec::new(),
            max_depth: None,
            program_model: ProgramModel::ThreadSpmd,
        }
    }

    /// The same kernel declared in `model` (see [`ProgramModel`]).
    #[must_use]
    pub fn with_program_model(mut self, model: ProgramModel) -> Self {
        self.program_model = model;
        self
    }

    /// The same function with at most `depth` activations at once, so it may call itself (see [`KernelFn::max_depth`]).
    #[must_use]
    pub fn with_max_depth(mut self, depth: u32) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// The same kernel with the pointer array `local` kept in `Shared` memory (see [`KernelFn::shared_pointer_arrays`]).
    #[must_use]
    pub fn with_shared_pointer_array(mut self, local: u32) -> Self {
        self.shared_pointer_arrays.push(local);
        self
    }

    /// The same kernel with `group` declared (see [`LocalGroup`]); its index in [`KernelFn::groups`] is what [`CallArg::Group`] names.
    #[must_use]
    pub fn with_group(mut self, group: LocalGroup) -> Self {
        self.groups.push(group);
        self
    }

    /// The same kernel with scalar parameter `param` a specialization constant of value `default` (see [`SpecConst`]).
    #[must_use]
    pub fn with_spec_const(mut self, param: u32, default: SpecValue) -> Self {
        self.spec_consts.push(SpecConst::new(param, default));
        self
    }

    /// The same function under the fast-math reading (see [`KernelFn::fast_math`]).
    #[must_use]
    pub fn with_fast_math(mut self) -> Self {
        self.fast_math = true;
        self
    }

    /// The same function with buffer parameter `param` declared `restrict` (see [`KernelFn::restrict_params`]).
    #[must_use]
    pub fn with_restrict(mut self, param: u32) -> Self {
        self.restrict_params.push(param);
        self
    }

    /// The same function asking not to be inlined (see [`KernelFn::no_inline`]).
    #[must_use]
    pub fn with_no_inline(mut self) -> Self {
        self.no_inline = true;
        self
    }

    /// The same kernel launched with `launch`.
    #[must_use]
    pub fn with_launch(mut self, launch: LaunchShape) -> Self {
        self.launch = Some(launch);
        self
    }

    /// The same function with `local` as its result (what a [`Stmt::Call`] of it receives).
    #[must_use]
    pub fn with_result(mut self, local: u32) -> Self {
        self.result = Some(local);
        self
    }

    /// The same function with `locals` as the values after its result (what a [`Stmt::CallTuple`] of it also
    /// receives): `with_result(a).with_results([b, c])` returns `(a, b, c)`.
    #[must_use]
    pub fn with_results(mut self, locals: impl Into<Vec<u32>>) -> Self {
        self.results = locals.into();
        self
    }

    /// Every value this function returns, in order: [`Self::result`] then [`Self::results`].
    pub fn all_results(&self) -> impl Iterator<Item = u32> + '_ {
        self.result.into_iter().chain(self.results.iter().copied())
    }

    /// The same kernel with the schedule `schedule` (ROADMAP S2; see [`Self::schedule`]).
    #[must_use]
    pub fn with_schedule(mut self, schedule: ScheduleSpec) -> Self {
        self.schedule = Some(Box::new(schedule));
        self
    }

    /// The same kernel with the allocations `allocs`.
    #[must_use]
    pub fn with_allocs(mut self, allocs: Vec<AllocDecl>) -> Self {
        self.allocs = allocs;
        self
    }
}

/// Why a [`KernelFn`] is not well formed. The first violation, in program order.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KernelError {
    /// A local id is not in `locals`.
    UnknownLocal {
        /// The id.
        local: u32,
    },
    /// A local is read or assigned before any statement declares it.
    UseBeforeLet {
        /// The id.
        local: u32,
    },
    /// A local is used after the block that declared it closed.
    OutOfScope {
        /// The id.
        local: u32,
    },
    /// A `Let`, `Load` or `For` declares an id that is already in scope.
    Redeclared {
        /// The id.
        local: u32,
    },
    /// Two types that must be equal are not (`what` names the position).
    TypeMismatch {
        /// Where.
        what: &'static str,
    },
    /// An expression does not type-check.
    Type(TypeError),
    /// An intent-layer leaf (`Input`, `Param`, `Reduced`, `Coord`, `CoordInt`) inside a kernel.
    IntentLeaf {
        /// The node kind.
        node: &'static str,
    },
    /// `Break` or `Continue` outside a loop.
    BreakOutsideLoop,
    /// A statement after an unconditional `Break`, `Continue` or `Return` in the same block.
    Unreachable,
    /// A `Store` to a buffer that is not `Write` or `ReadWrite`.
    WriteToReadOnly {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// An `AtomicRmw` or `AtomicCas` outside the v1 form: a `ReadWrite` global buffer or `Shared`
    /// element of an integer type, `Relaxed` order, `Device` scope, no compare-and-exchange yet.
    AtomicUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A function that contradicts the module's [`ModuleNumerics`]: an `f32` flush (an operation's own `ftz`, or
    /// [`KernelFn::fast_math`]) in a module whose `f32` denormal mode is [`DenormMode::Preserve`].
    NumericsConflict {
        /// What is wrong.
        what: &'static str,
    },
    /// A sync form whose semantics has not landed (a `Relaxed` or `Thread`/`Cluster` `Fence`, a barrier kind): the
    /// shape is reserved, the checker refuses it, so no producer builds a kernel an interpreter would then have to guess about.
    SyncUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Call` names a function that is not in the module (or `check_module` names an entry that is not).
    BadCallee {
        /// The index.
        callee: u32,
    },
    /// A `Call` passes a different number of arguments than the callee has parameters.
    CallArity {
        /// The callee's parameter count.
        expected: usize,
        /// The call's argument count.
        found: usize,
    },
    /// A `Call` argument does not fit its parameter: the wrong kind, a different element type, a role the
    /// caller's buffer does not have.
    CallArgMismatch {
        /// The argument position.
        arg: usize,
        /// What is wrong.
        what: &'static str,
    },
    /// The call graph has a cycle through this function, and it declares no [`KernelFn::max_depth`] (or the cycle goes
    /// through a `LaunchGrid`, which has no bound).
    CallCycle {
        /// The index of a function on the cycle.
        callee: u32,
    },
    /// A `Call` asks for a result the callee does not have.
    CallResult {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::Mma` the checker refuses: what is wrong with the atom, the launch or a fragment.
    MmaUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// An `mbarrier` statement the checker refuses: a barrier place that is not a `Shared` 64-bit element, or an operand
    /// that is not an integer.
    MbarrierUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::For` unroll hint the checker refuses (a factor of 0).
    UnrollUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A bulk copy the checker refuses (`CopyBulk`, `CopyUnpack`, `CopyBulkStore`): a side that is not in the memory
    /// space the statement needs, mismatched element types, a size that is not a multiple of 16 bytes, or a barrier that
    /// is not a `Shared` 64-bit element.
    BulkCopyUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A warp role the checker refuses (`ExecId::WarpRole`): a range outside the block, an overlap, a nesting, a block-wide
    /// barrier inside a role, or the leaf used other than as the whole condition of an `if` with no `else`.
    WarpRoleUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::Wgmma` the checker refuses: a launch that is not whole warpgroups of 32-lane subgroups, an `n` or element
    /// type outside the modelled set, a tile that is not a `Shared` place, or a fragment of the wrong space or length.
    WgmmaUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A [`Stmt::RegisterBudget`] the checker refuses.
    RegisterBudgetUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::StreamKShare`, `Stmt::WorkRequest` or `Stmt::GridRegisters` the checker refuses.
    GridWorkUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A named barrier the checker refuses: a scope other than `Block`, an id above 15, or a thread count that is not a
    /// positive whole number of 32-lane warps within the block.
    NamedBarrierUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::Tcgen05Mma`, `Tcgen05Commit` or `Tcgen05Ld` the checker refuses, or an ordinary access to a `Tensor`
    /// allocation: a launch whose subgroup is not 32 lanes, an `n` or element type outside the modelled set, a tile that
    /// is not a `Shared` place, a tensor allocation that is not a multiple of 128 32-bit elements, or a fragment of the
    /// wrong space or length.
    Tcgen05Unsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::MatrixLoad` the checker refuses: what is wrong with the launch, the source or the destination.
    MatrixLoadUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::MatrixStore` the checker refuses: what is wrong with the launch, the fragment or the destination.
    MatrixStoreUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::MaskedSync`, a `Stmt::MaskedCollective` or a split `Cluster` barrier the checker refuses.
    ParticipantsUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::Collective` before its semantics has landed: the shape is reserved.
    CollectiveUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Call` outside a module (`check_kernel` alone), or something a callee may not yet be: the shape is
    /// accepted only where the module checker can resolve it.
    CallUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Stmt::ExternCall` names a declaration that is not in the module.
    BadExtern {
        /// The index.
        decl: u32,
    },
    /// An [`ExternDecl`] or a `Stmt::ExternCall` the checker refuses: a declaration at odds with its own effects, a
    /// body of the wrong shape, a reference of the wrong signature, a call with the wrong arity, argument or result
    /// type, or an `ExternCall` outside a module.
    ExternUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A [`Stmt::CopyAsync`] the checker refuses: a destination that is not a `Shared` allocation, a source that is
    /// not a global buffer, or a size other than 4, 8 or 16 bytes.
    AsyncUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A pointer local, a `SetPtr` or a `Place::Ptr` the checker refuses (ROADMAP U9c).
    Pointer {
        /// The local.
        local: u32,
        /// What is wrong.
        why: &'static str,
    },
    /// A `Load` from a buffer that is not `Read` or `ReadWrite`.
    ReadFromWriteOnly {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// A `Place` names a parameter that is not a buffer, or carries the wrong number of
    /// coordinates, or a coordinate that is not an integer.
    BadPlace {
        /// The buffer parameter index.
        buffer: u32,
    },
    /// An `Assign` to a `For` counter inside that loop's body.
    CounterAssigned {
        /// The id.
        local: u32,
    },
    /// An `Assign` to a scalar-parameter local.
    ParamAssigned {
        /// The id.
        local: u32,
    },
    /// An `Exec` leaf or a `Barrier` in a kernel whose `launch` is `None`.
    ExecWithoutLaunch,
    /// An `Exec` axis above 2.
    ExecAxisOutOfRange {
        /// The axis.
        axis: u8,
    },
    /// A launch with a zero extent, or a subgroup range that is empty or starts at 0.
    BadLaunch,
    /// A kernel's compute type is a dtype that is stored but not computed: `F8E3M4`, `F8UE4M3`, `F8UE5M3` or `F8E8M0`. Each is admitted
    /// as a parameter, local or allocation, held in one byte and read and written through a `Cast`.
    /// `I128`, `U128`, `I256` and `U256` are **computed since 0.61.3** (E2) and `F128` since the E3 oracle wiring; whether an
    /// emitter lowers any of these is the emitter's to refuse by name (`docs/emitter-migration-b1.md`). The 6-bit floats run
    /// (`tests/f6_storage.rs`). A `Cast` into an MX element (`F4E2M1`, `F6*`) needs `Saturation::ClampFinite`, else
    /// `IllegalCast`.
    DtypeNotComputed {
        /// The dtype.
        dtype: ElementKind,
    },
    /// `LaneId`, `SubgroupId` or `SubgroupSize` in a launch that names no subgroup size.
    SubgroupIdWithoutSubgroup,
    /// An allocation declared in `MemorySpace::Global` (launch-wide scratch) by a kernel with no launch shape.
    AllocSpace {
        /// The allocation index.
        alloc: u32,
    },
    /// An allocation whose extent is a zero `Static`, or a `Param` that is not an integer scalar
    /// parameter local.
    AllocExtent {
        /// The allocation index.
        alloc: u32,
    },
    /// An allocation's `layout` or `align_bytes` breaks a rule of `docs/design-swizzled-allocation.md` (the reason is named): a layout
    /// only on `Shared` with a `Static` extent equal to its size, an injective layout inside the extent, a swizzle whose period
    /// divides the byte extent and whose base is at least the element width, and a swizzled allocation aligned to the period.
    AllocLayout {
        /// The allocation index.
        alloc: u32,
        /// The rule, in words.
        why: &'static str,
    },
    /// The exponent (or order) operand of `Ldexp`, `Jn` or `Yn` (ROADMAP U44) is carried as a float and must be **syntactically an
    /// integer**: a `Cast` from an integer type, or an integer-valued constant with `|n|` within the float type's exact-integer
    /// bound (`2^24` for `F32`, `2^53` for `F64`); a float computed by arithmetic, loaded or compared is refused here, by name.
    NonIntegerExponent {
        /// The operation's name, e.g. `"Ldexp"`.
        op: &'static str,
    },
    /// A bare float constant ([`ScalarExpr::Const`]) in a kernel whose compute type is an integer. A literal there is spelled
    /// [`ScalarExpr::ConstInt`]; the oracle evaluates no float literal as an integer, so the checker names it instead of
    /// admitting a kernel nothing can run (a float-compute kernel already refuses the same literal as a buffer coordinate).
    FloatConstInIntegerKernel,
    /// A [`LocalGroup`] breaks a rule of `docs/options-u52-aggregate-locals.md` (the reason is named): a local in two groups, a
    /// shape the kind does not allow, or a name that is empty or repeated.
    LocalGroup {
        /// The group's index in [`KernelFn::groups`].
        group: u32,
        /// The rule, in words.
        why: &'static str,
    },
    /// A [`Stmt::LetGroup`], [`Stmt::AssignGroup`], [`Stmt::StoreAggregate`] or [`Stmt::LoadGroup`] that
    /// [`KernelFn::resolve_aggregates`] cannot rewrite: the group does not exist, or the value is not an aggregate with
    /// one leaf per local of the group (per member of the store, of which there is at least one).
    AggregateStatement {
        /// The rule, in words.
        why: &'static str,
    },
    /// A [`Stmt::LoadLanes`] or [`Stmt::StoreLanes`] that [`KernelFn::resolve_aggregates`] cannot rewrite into lane accesses
    /// (the rule is named).
    LaneAccess {
        /// The rule, in words.
        why: &'static str,
    },
    /// A [`Stmt::ScheduleHint`] is not well formed (the reason is named): a `GroupBarrier` of size 0, a `Loop`
    /// or `LoopWarpSpecialize` hint outside a loop, or a `Loop` hint with 0 stages.
    ScheduleHint {
        /// The rule, in words.
        why: &'static str,
    },
    /// An allocation's `init` breaks a rule of `docs/options-u40-constant-tables.md` (the reason is named): only a `Constant` or `Private`
    /// allocation of a `Static` extent carries one, one value per element, each representable in the element type.
    AllocInit {
        /// The allocation index.
        alloc: u32,
        /// The rule, in words.
        why: &'static str,
    },
    /// A tile allocation or tile statement breaks a rule (the reason is named): a `Tile` space and a tile shape agree, a tile
    /// statement names a tile of the right shape and element types, and no ordinary access reaches a tile.
    Tile {
        /// The allocation index (or the first tile the statement names).
        alloc: u32,
        /// The rule, in words.
        why: &'static str,
    },
    /// The kernel's [`KernelFn::schedule`] is not well formed (ROADMAP S2): the first violation `check_schedule` found.
    Schedule(ScheduleError),
    /// A tile declaration in [`KernelFn::tiles`] is not well formed: the first violation `check_tiles` found.
    TileDecl(crate::kernel_tile::TileError),
    /// A tile value is not well formed ([`crate::kernel_tile_value`]).
    TileValue(crate::kernel_tile_value::TileValueError),
    /// A specialization constant that names no scalar parameter, names one twice, or whose default is not of the parameter's
    /// kind (an integer default for a floating parameter, a float for an integer, or an integer outside the type's range).
    BadSpecConst {
        /// The index into [`KernelFn::spec_consts`].
        index: u32,
    },
    /// An entry of [`KernelFn::restrict_params`] that names no buffer parameter, or names one twice.
    BadRestrict {
        /// The index into [`KernelFn::restrict_params`].
        index: u32,
    },
    /// A `Store` to a `Constant` allocation.
    WriteToConstant {
        /// The allocation index.
        alloc: u32,
    },
    /// A `Shared` allocation used in a kernel with no launch (shared memory is per block).
    SharedWithoutLaunch {
        /// The allocation index.
        alloc: u32,
    },
    /// A [`Place::ClusterPeer`] in a kernel whose launch names no cluster dimensions, or on an allocation that is not
    /// `Shared`.
    ClusterPeerUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A [`Place::Peer`] in a launch that spans one device.
    PeerUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A [`Place::Multicast`] that a `Load`, `AtomicCas` or `AtomicRmw` form, element or scope does not admit.
    MulticastUnsupported {
        /// What is wrong.
        what: &'static str,
    },
    /// A `Barrier` or collective at a scope it does not admit (a `Warpgroup` `Barrier` must be `Full`, in a launch of whole
    /// warpgroups).
    BadBarrierScope,
    /// A `Barrier` under control that may differ between the threads of its scope. The rule is
    /// conservative (decision D-R4-5): it rejects some uniform programs.
    BarrierDivergent,
    /// A `Subgroup`-scope [`Stmt::Collective`] or [`Stmt::CollectiveTuple`] reached after a `Return` that some lanes of
    /// its subgroup may have taken (the `Return` sat under control that may differ between the lanes of one subgroup).
    /// The oracle runs a collective over every lane of the subgroup, while a device operates on the lanes still active,
    /// so a kernel that exits a subset of the lanes first has no single meaning at the collective (ROADMAP U63; board 506).
    /// A `Return` under warp-uniform control, which removes whole subgroups, is not refused.
    CollectiveAfterReturn,
}
