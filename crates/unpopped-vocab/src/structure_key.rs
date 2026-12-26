// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structure-class keying for AOT kernel specialization.
//!
//! A [`StructureKey`] is the canonical identity of an *input/output layout
//! class* — the join token shared across three consumers (per the Baracuda↔Fuel
//! boundary contract in `baracuda:docs/design/kernel-specialization.md`):
//!
//! 1. **runtime dispatch** — pick the specialized kernel registered for a key;
//! 2. **FKC predicate generation** — a generated kernel contract's admissibility
//!    predicate *is* its structure key, so the planner's miss signal is honest;
//! 3. **telemetry tagging** — Fuel tags each dispatch/miss record with the
//!    key's [`StructureKey::to_token`] string.
//!
//! The key is computed by [`structure_key`] from a slice of [`OperandDesc`] —
//! the **minimal operand-description projection** the key reads. Each
//! `OperandDesc` is populated by the consuming runtime from its own device
//! tensor / buffer view; that view-to-`OperandDesc` adapter lives in the runtime
//! crate, not in this driver-free vocabulary. No consumer reimplements the key —
//! they all call this one function, so the build matrix and the runtime lookup
//! speak the same language by construction.
//!
//! # Scope (v1)
//!
//! This first cut targets the elementwise specialization pilot. It derives the
//! per-operand and whole-key predicate axes (contiguity, broadcast, flip,
//! vector width, inner-extent divisibility, index width, effective rank, work
//! class) from raw shape/stride/alignment. The following are deliberately left
//! for follow-ups and are called out at their use sites:
//!
//! - **Reduction keying** ([`StructureKey::reduce_axes`] is always empty here).
//! - **Quant-aware keying** — *no longer a gap of this kind, and the bullet
//!   that used to sit here described a field that has been removed.* sk4 §3.2
//!   settles a block's shared scale as a **sibling operand** rather than a
//!   field on the operand it scales, so it reaches the key through the operand
//!   list like any other operand (see [`OperandDesc`]). The residual limit is
//!   bucket saturation, not the model: divisibility saturates at `d16` and
//!   vector width at `v8`, so any two block counts ≥ 16 derive the same token
//!   while smaller ones genuinely differ — measured in
//!   `tests/scale_sibling_model.rs`.
//! - **Full canonicalization** (size-1 squeeze is applied; adjacent-contiguous
//!   merge feeds the effective rank; legality-aware axis *reordering*
//!   to maximize cell-merging is a follow-up).

use crate::{ElementKind, OpCategory, TargetId};

/// Maximum tensor rank the structure key supports — matches the rank ceiling
/// of every strided baracuda kernel (`baracuda::coord` `MAX_RANK`).
pub const MAX_RANK: usize = 8;

/// Maximum number of operands (inputs + output) a single key describes.
pub const MAX_OPERANDS: usize = 16;

/// Structure-key schema version. Bumped when a predicate axis is added or
/// altered; old-version tokens stay distinguishable by this field.
///
/// v2 (D8, 2026-07-19): aligned the token codec to KISS-Classify — the
/// namespaced `target_capability` (`cuda:sm89`, §6.8) replaces the bare `sm89`
/// arch token, and the index-width field is spelled `ix32`/`ix64` (§6.7-0003,
/// deliberately distinct from the `i32`/`i64` dtype tokens).
///
/// v3 (sk3 RFC D1+D4+D5, 2026-07-22): the gem precision coordinates, landed as
/// ONE bump per the "grow the key once" pin. The gem contraction field gains a
/// REQUIRED trailing `/<wdt>/<acc>/<out>/<mp>` group (weight dtype, accumulator
/// dtype, output dtype, math-precision `st`/`rm`) after the optional
/// `/b<class>`; the spec-forbidden `f32s` dtype token retires into `<mp>` (D4 —
/// strict-SIMT f32 = `f32`-primary + `st`, TF32 = `f32`-primary + `rm`); and
/// the FP8 spellings go variant-explicit (`e4m3` → `e4m3fn`; `e5m2` is already
/// variant-explicit and unchanged; the AMD `e4m3fnuz`/`e5m2fnuz` spellings are
/// reserved, unused). Non-gem cells change only the version prefix.
///
/// v5 (KISS-CLASSIFY 6.5-0006/0015, 6.3-0009a, 6.6-0008; KISS#535/#536): the
/// 24 op-family codes are **gone** and the field is the **derived** seven-class
/// cell class (`ctr`/`ndx`/`rdc`/`ew1`/`ew2`/`ew3`/`oth`); an operand that
/// carries a `quant` record appends `dl`/`dc` to its sub-key; and an own axis of
/// extent 1 counts as stride 0 for the broadcast mask. None of the three is
/// additive, so this is a schema event. `StructureKey::op` is replaced by
/// [`StructureKey::cell_class`].
pub const STRUCTURE_KEY_VERSION: u16 = 8;

// ===========================================================================
// Predicate axes
// ===========================================================================

/// Width of the integer arithmetic used for element offsets.
///
/// `int32` offset math is materially cheaper (fewer registers, tighter loops);
/// the boundary is 2³¹ elements and is architecture-independent.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum IdxWidth {
    /// All element offsets fit in `i32` (`< 2³¹`).
    Idx32,
    /// At least one offset needs `i64`.
    Idx64,
}

/// Per-operand memory-layout class — the single most codegen-relevant axis.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum Contiguity {
    /// Row-major packed: linear addressing, no coordinate unravel.
    #[default]
    Contig,
    /// Innermost (fastest-varying) axis has stride 1, outer axes strided:
    /// the inner loop vectorizes even though the outer walk is strided.
    InnerContig,
    /// Arbitrary strides — full coordinate unravel per element.
    Strided,
    /// At least one axis has stride 0 — the load can be hoisted out of the loop.
    Broadcast,
}

/// Achievable vectorized access width, derived from base-pointer alignment,
/// innermost stride/extent, and dtype size. `ld.128`/`st.128` (V4 for f32, V8
/// for f16) versus scalar is 2–4× on bandwidth-bound ops.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum VecWidth {
    /// One element per access.
    #[default]
    Scalar,
    /// Two elements per access.
    V2,
    /// Four elements per access.
    V4,
    /// Eight elements per access.
    V8,
}

/// Divisibility bucket of an operand's innermost extent — drives remainder-loop
/// elimination and full unrolling. The ladder is `Div16 ⊐ Div8 ⊐ Div4 ⊐ Div2 ⊐ Any`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum DivBucket {
    /// Inner extent divisible by 16.
    Div16,
    /// Divisible by 8 (but not 16).
    Div8,
    /// Divisible by 4 (but not 8).
    Div4,
    /// Divisible by 2 (but not 4).
    Div2,
    /// No useful power-of-two divisor.
    #[default]
    Any,
}

/// Total-work size class — replaces a "stepped max-dim" axis. Tiny work wants a
/// single-warp or single-block kernel (no grid-stride, no millions of idle
/// threads); everything larger is one grid-stride kernel.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WorkClass {
    /// Fits in one warp (≤ 32 elements).
    OneWarp,
    /// Fits in one block (≤ 1024 elements).
    OneBlock,
    /// Larger — a grid-stride loop.
    GridStride,
}

/// A bitmask over canonical axes (bit `i` ⇒ axis `i`). Used for the broadcast
/// axis set and the reduction axis set; rank is capped at [`MAX_RANK`] so a
/// single byte suffices.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct AxisMask(pub u8);

impl AxisMask {
    /// The empty mask (no axes set).
    pub const EMPTY: AxisMask = AxisMask(0);

    /// `true` if `axis` is set.
    #[inline]
    #[must_use]
    pub const fn is_set(self, axis: u8) -> bool {
        axis < 8 && (self.0 >> axis) & 1 == 1
    }

    /// Set `axis` (no-op if `axis >= 8`).
    #[inline]
    pub fn set(&mut self, axis: u8) {
        if axis < 8 {
            self.0 |= 1 << axis;
        }
    }

    /// `true` if no axes are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Structural size class of one contraction dimension — **classes, never
/// literal extents** (the §1 non-negotiable). Thresholds are v1 and tunable;
/// they exist to split the vendor-owned regime (all-`Large` → cuBLAS/CUTLASS)
/// from the generated long tail (`Tiny` M/N = the FlashDecoding++ flat-GEMM /
/// decode GEMV-adjacent cell).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SizeClass {
    /// ≤ 8 — the skinny/decode regime.
    Tiny,
    /// 9..=128.
    Small,
    /// 129..=2048.
    Mid,
    /// > 2048 — the vendor-tuned regime when all three dims are here.
    Large,
}

impl SizeClass {
    /// Classify an extent.
    #[must_use]
    pub fn of(extent: i64) -> SizeClass {
        match extent {
            i64::MIN..=8 => SizeClass::Tiny,
            9..=128 => SizeClass::Small,
            129..=2048 => SizeClass::Mid,
            _ => SizeClass::Large,
        }
    }
}

/// Math-precision coordinate of the sk3 gem cell (RFC D4 / KISS-Ops §6.17):
/// the input-rounding axis that replaced the spec-forbidden `f32s` dtype token.
///
/// Deliberately a 2-value key code, not the full `MathPrecision` enum — the key
/// only needs the mantissa-reduction axis; the §6.17 semantics layer resolves a
/// code to a concrete mode per `(primary_dtype, target_capability)` (`rm` on
/// `f32`-primary `cuda:sm80+` = TF32: 10 mantissa bits, RNE, exponent carry).
/// Codes never begin with `b` (that prefix is the batch coordinate's, §4.1.2 of
/// the RFC), so the geometry and precision groups never collide in spelling.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MpCode {
    /// `st` — bit-stable / strict: no input rounding; each operand enters the
    /// multiply at its full storage-dtype mantissa (the retired `F32Strict`
    /// semantics on an `f32`-primary cell).
    St,
    /// `rm` — reduced-mantissa: operand mantissas are rounded to a pinned
    /// narrower width before compute (per §6.17's `(bits, rounding_mode)` pin).
    Rm,
}

/// Storage-order class of a contraction operand: `perm[d]` is the storage axis
/// read at role/logical position `d` (identity = canonical row-major). Copy,
/// heap-free; the identity default serializes byte-identically (additive codec).
///
/// `Eq`/`Hash` are HAND-WRITTEN, not derived, and are keyed on `(rank,
/// perm())` only — the don't-care tail of `perm` past `rank` is excluded.
/// `identity(rank)` fills the *entire* `[u8; MAX_RANK]` array with
/// `[0,1,…,MAX_RANK-1]`, while `from_perm(p)` fills only `perm[..p.len()]`
/// and leaves the tail zeroed; the two constructors can therefore produce
/// byte-different arrays for the SAME logical permutation (e.g. `identity(2)`
/// = `[0,1,2,3,4,5,6,7]` vs `from_perm(&[0,1])` = `[0,1,0,0,0,0,0,0]`), and a
/// derived `Eq`/`Hash` (which compares/hashes the full array) would wrongly
/// treat them as distinct. `ContractionKey` embeds this type and derives
/// `Eq`/`Hash` itself for dispatch-table keying, so padding-invariance here
/// is load-bearing for the whole key.
#[derive(Copy, Clone, Debug)]
pub struct LayoutOrder {
    perm: [u8; MAX_RANK],
    rank: u8,
}
impl Default for LayoutOrder {
    fn default() -> Self {
        Self::identity(0)
    }
}
impl PartialEq for LayoutOrder {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.perm() == other.perm()
    }
}
impl Eq for LayoutOrder {}
impl std::hash::Hash for LayoutOrder {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.rank.hash(state);
        self.perm().hash(state);
    }
}
impl LayoutOrder {
    /// The identity (canonical row-major) order for a `rank`-dimensional operand.
    #[must_use]
    pub fn identity(rank: u8) -> Self {
        let mut perm = [0u8; MAX_RANK];
        for (i, p) in perm.iter_mut().enumerate() {
            *p = i as u8;
        }
        Self { perm, rank }
    }
    /// Build a `LayoutOrder` from an explicit permutation.
    ///
    /// # Panics (debug only)
    /// Debug-asserts `p.len() <= MAX_RANK`; a release build silently panics
    /// later on the slice-index copy instead (unchanged from before — this is
    /// a clearer diagnostic for a miscall, not a new invariant).
    #[must_use]
    pub fn from_perm(p: &[u8]) -> Self {
        debug_assert!(
            p.len() <= MAX_RANK,
            "LayoutOrder::from_perm: permutation length {} exceeds MAX_RANK {MAX_RANK}",
            p.len()
        );
        let mut perm = [0u8; MAX_RANK];
        perm[..p.len()].copy_from_slice(p);
        Self {
            perm,
            rank: p.len() as u8,
        }
    }
    /// `true` if this order is the canonical row-major identity.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        (0..self.rank as usize).all(|i| self.perm[i] as usize == i)
    }
    /// The permutation (`perm[d]` = storage axis at logical position `d`).
    #[must_use]
    pub fn perm(&self) -> &[u8] {
        &self.perm[..self.rank as usize]
    }
}

/// Contraction-only structure facts (design §5.4 / the item-10 spike), carried
/// as `StructureKey::contraction` — `None` for every non-contraction cell so
/// non-GEMM tokens serialize **byte-identically** to the pre-contraction codec
/// (the token gains an optional trailing field only when these facts exist).
///
/// v1 scope = the canonical rank-2 row-major dense cell (`lhs [M,K] · rhs
/// [K,N] → out [M,N]`): the M/N/K size classes drive the vendor gate, the
/// K-alignment class the (future) MMA fragment / tail handling. Layout classes
/// join when the node grows past the pilot.
///
/// sk3 (D1+D4+D5) adds the precision/compute coordinate set — `wdt`/`acc`/
/// `out`/`mp` — the RFC's fix for the §6.6-0018 collision (a mixed-input FP8
/// GEMM and a homogeneous one, or SIMT-f32 and TF32-f32, previously derived
/// byte-identical tokens).
///
/// The lhs/rhs `LayoutOrder` fields (item 1 of the layout/shape ramp) are
/// additive like `batch`: an identity order serializes byte-identically to
/// the pre-order codec, so only a transposed/permuted operand adds a token
/// component. `derive_contraction` derives real (possibly non-identity)
/// values via `classify_mat_layout` — a packed transpose/permutation of
/// lhs/rhs is accepted (sub-spec A); a genuinely non-packed operand still
/// declines the whole cell to `None` (sub-spec D).
/// # Reserved for growth
///
/// `#[non_exhaustive]`, and the constructor below exists so that reservation
/// costs a caller nothing. This is not speculative: `StructureKey` gained
/// `acc_mp` at sk4 and `ContractionKey` gained `batch`, then `lhs_order` /
/// `rhs_order`, then the whole `wdt`/`acc`/`out`/`mp` precision group across
/// three schema revisions. Every one of those was a source-breaking change for
/// anyone constructing the struct literally, on top of the wire change that was
/// the actual point. **Reserving the type converts the next one into an ordinary
/// additive release** — the schema still moves, but downstream code does not
/// have to be edited to keep compiling.
///
/// Measured rather than asserted: seeding a new field on this struct and fixing
/// only the in-crate construction sites leaves the downstream `unpopped` crate
/// compiling with **zero** errors. Before the reservation, adding `acc_mp` to
/// [`StructureKey`] broke every literal construction downstream.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct ContractionKey {
    /// Size class of M (lhs rows / out rows).
    pub m: SizeClass,
    /// Size class of N (rhs cols / out cols).
    pub n: SizeClass,
    /// Size class of K (the contracted dim).
    pub k: SizeClass,
    /// Divisibility of K (remainder/tail handling; future MMA-k legality).
    pub k_div: DivBucket,
    /// Size class of the leading batch dim for a rank-3 batched contraction
    /// (`[B,M,K]·[B,K,N] → [B,M,N]`); `None` for the plain rank-2 cell. Additive:
    /// a `None` batch serializes byte-identically to the pre-batch codec — only a
    /// batched cell carries the `/b<class>` token component (before the
    /// precision group, per the RFC: batch is an iteration-structure fact, so
    /// it sits with the geometry).
    pub batch: Option<SizeClass>,
    /// Storage-order class of the lhs operand (identity = canonical row-major).
    pub lhs_order: LayoutOrder,
    /// Storage-order class of the rhs operand (identity = canonical row-major).
    pub rhs_order: LayoutOrder,
    /// Operand-1 (weight) dtype — canonical (never `F32Strict`; the strict axis
    /// rides [`ContractionKey::mp`]).
    pub wdt: ElementKind,
    /// Accumulator / compute dtype (D5's key half). Derived by the canonical
    /// accumulator lattice (`contraction_acc`); the cell's contract MUST
    /// declare the same dtype as `accumulation_type` (KISS-Contract §6.8 pin).
    pub acc: ElementKind,
    /// Output operand dtype (Fuel #22) — canonical (never `F32Strict`).
    pub out: ElementKind,
    /// Math-precision coordinate (D4) — the `f32s` replacement.
    pub mp: MpCode,
    /// The dtype of the quantized weight's designated **scale operand**
    /// (KISS-CLASSIFY-6.6-0022, `sk6`): the optional last coordinate
    /// `q<dtype>`. `None` when the caller designates no scale operand, in which
    /// case the coordinate is omitted — never empty, never a placeholder. A
    /// closed-set, non-reserved §6.1 dtype; an `f8e8m0` scale and an `f16` scale
    /// decode the same stored values to different numbers, so they are
    /// different cells.
    pub scale: Option<ElementKind>,
    /// The weight's block length (`sk8`, KISS-CLASSIFY-6.6-0022): the last coordinate `g16` or `g32`, the product of the weight's
    /// `block_shape` (the group axis is implied, not keyed). Present iff a [`scale`](Self::scale) is designated.
    pub block: Option<BlockLength>,
}

/// The closed set of block lengths a quantized weight may key (`sk8`): `16` or `32` elements.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum BlockLength {
    /// A 16-element block (`g16`).
    G16,
    /// A 32-element block (`g32`).
    G32,
}

impl BlockLength {
    /// The element count of the block.
    #[must_use]
    pub const fn elements(self) -> u64 {
        match self {
            Self::G16 => 16,
            Self::G32 => 32,
        }
    }

    /// The block length of `elements` elements, or `None` outside the closed set `{16, 32}`.
    #[must_use]
    pub const fn from_elements(elements: u64) -> Option<Self> {
        match elements {
            16 => Some(Self::G16),
            32 => Some(Self::G32),
            _ => None,
        }
    }

    /// The token spelling (`g16`, `g32`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::G16 => "g16",
            Self::G32 => "g32",
        }
    }
}

impl ContractionKey {
    /// The canonical **rank-2, row-major, non-batched** dense cell.
    ///
    /// The three additive coordinates default to their identity — no batch,
    /// identity layout orders — which is exactly the shape that serializes
    /// byte-identically to the pre-batch, pre-order codec. Add them with
    /// [`with_batch`](Self::with_batch), [`with_lhs_order`](Self::with_lhs_order)
    /// and [`with_rhs_order`](Self::with_rhs_order); each is a real deviation
    /// from canonical and each adds a token component, so each is opt-in rather
    /// than a parameter every caller has to pass `None` for.
    ///
    /// `m`, `n` and `k` are all [`SizeClass`], so the compiler cannot catch a
    /// transposition between them — pass them in the order the cell is written,
    /// `lhs [M,K] · rhs [K,N] → out [M,N]`.
    #[must_use]
    pub fn new(
        m: SizeClass,
        n: SizeClass,
        k: SizeClass,
        k_div: DivBucket,
        wdt: ElementKind,
        acc: ElementKind,
        out: ElementKind,
        mp: MpCode,
    ) -> Self {
        Self {
            m,
            n,
            k,
            k_div,
            batch: None,
            lhs_order: LayoutOrder::identity(2),
            rhs_order: LayoutOrder::identity(2),
            wdt,
            acc,
            out,
            mp,
            scale: None,
            block: None,
        }
    }

    /// Key the weight's block length (`/g16` or `/g32`, `sk8`): required beside a designated scale, refused without one.
    #[must_use]
    pub const fn with_block(mut self, block: BlockLength) -> Self {
        self.block = Some(block);
        self
    }

    /// Key the dtype of the quantized weight's scale operand (`/q<dtype>`,
    /// KISS-CLASSIFY-6.6-0022). Opt-in like the other additive coordinates: a
    /// cell with no designated scale operand omits it.
    #[must_use]
    pub const fn with_scale(mut self, scale: ElementKind) -> Self {
        self.scale = Some(scale);
        self
    }

    /// Make this a batched (rank-3) cell: `[B,M,K]·[B,K,N] → [B,M,N]`.
    ///
    /// Also re-seats any identity layout orders at rank 3, since a batched cell's
    /// identity is a different permutation from a rank-2 one — leaving a rank-2
    /// identity on a batched cell would encode an order the cell does not have.
    #[must_use]
    pub fn with_batch(mut self, batch: SizeClass) -> Self {
        self.batch = Some(batch);
        if self.lhs_order.is_identity() {
            self.lhs_order = LayoutOrder::identity(3);
        }
        if self.rhs_order.is_identity() {
            self.rhs_order = LayoutOrder::identity(3);
        }
        self
    }

    /// Set the lhs storage order (identity = canonical row-major).
    #[must_use]
    pub const fn with_lhs_order(mut self, order: LayoutOrder) -> Self {
        self.lhs_order = order;
        self
    }

    /// Set the rhs storage order (identity = canonical row-major).
    #[must_use]
    pub const fn with_rhs_order(mut self, order: LayoutOrder) -> Self {
        self.rhs_order = order;
        self
    }
}

/// The sk4 non-contraction precision coordinate: `<acc>/<mp>`
/// (KISS-CLASSIFY-6.7-0013).
///
/// The gem-symmetric twin of [`ContractionKey`]'s `acc`/`mp` pair, for cells
/// that are not contractions. It occupies the **same** optional-trailing token
/// slot the contraction group occupies for `gem`, and a cell carries **at most
/// one** precision field — the two never coexist. That is what makes the
/// nine-or-ten-field decode unambiguous: the tenth field is resolved by the
/// op-family code, never by counting fields. See `carries_contraction_field`.
///
/// # Why this exists
///
/// Before sk4, a non-gem cell had nowhere to say "this reduction accumulates
/// wider than it computes". An `f16` trailing-axis reduction accumulating in
/// `f32` and one accumulating in `f16` derived byte-identical tokens, so a
/// dispatch table could not hold both and a cache could hand one cell's kernel
/// to the other. This field is the coordinate that separates them, and it
/// extends the strict-vs-reduced-mantissa axis (§6.7-0006) to reductions and
/// scans, where it previously collapsed.
///
/// It **declares** the accumulator/precision coordinate for identity. It does
/// not pin bit-level determinism — float accumulation may still be
/// order-invariant-nondeterministic (§6.17-0007).
///
/// # Construction
///
/// Prefer [`AccMp::new`], which returns `None` for a non-deviating pair. Rule
/// (d) makes the all-default spelling *invalid on the wire*, so a redundant
/// `AccMp` is a value that cannot be legally encoded; `new` refuses to build one
/// rather than deferring the problem to the encoder.
/// # Reserved, and that reservation carries a rule
///
/// `#[non_exhaustive]`, so [`AccMp::new`] is the only way to build one from
/// outside this crate — which makes rule (d) **structurally** unbreakable rather
/// than merely checked. A redundant all-default pair is not a value a consumer
/// can hold, so it is not a token a consumer can ask us to emit. Reserving the
/// type for a future precision coordinate and enforcing the clause turn out to
/// be the same edit.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct AccMp {
    /// Accumulator dtype. A §6.1 member, never reserved, never `F32Strict`
    /// (the strict axis rides [`AccMp::mp`], exactly as it does on a gem cell).
    pub acc: ElementKind,
    /// Math-precision coordinate — the same code set as the gem group's `<mp>`.
    pub mp: MpCode,
}

impl AccMp {
    /// The field as it must be spelled for a cell computing in `compute`, or
    /// `None` when neither coordinate deviates and the field must be **omitted**.
    ///
    /// This is rules (a), (c) and (d) of KISS-CLASSIFY-6.7-0013 expressed as a
    /// constructor: emitted iff the accumulator differs from the compute dtype
    /// **or** the math-precision differs from the default `st`; omitted entirely
    /// otherwise (not `-`, not empty); and never emitted all-default, which is a
    /// forbidden redundant emission that a decoder MUST reject.
    ///
    /// `compute` is folded through `canonical_dtype` first, so an `F32Strict`
    /// compute dtype compares against the `F32` its token actually spells — an
    /// `f32` accumulator on an `F32Strict` cell is *not* a deviation, and
    /// claiming otherwise would emit a field that says nothing.
    #[must_use]
    pub fn new(compute: ElementKind, acc: ElementKind, mp: MpCode) -> Option<Self> {
        let acc = canonical_dtype(acc);
        if acc == canonical_dtype(compute) && mp == MpCode::St {
            return None;
        }
        Some(Self { acc, mp })
    }
}

/// Whether a cell of this class carries the **contraction** group in the
/// optional-trailing token slot (`ctr`), as opposed to the non-contraction
/// `(acc + mp)` field (every other class).
///
/// The single source of truth for the tenth-field dispatch, deliberately shared
/// by the encoder and the decoder. KISS-CLASSIFY-6.7-0013 resolves the
/// nine-or-ten-field ambiguity "by the cell-class code" — **not** by field
/// count, and not by sniffing the payload's shape. A decoder that splits
/// positionally on a fixed count breaks silently the moment a cell widens from
/// nine fields to ten, and one that sniffs the payload would accept a
/// contraction group on an `rdc` cell instead of declining it.
const fn carries_contraction_field(class: CellClass) -> bool {
    matches!(class, CellClass::Ctr)
}

/// The coarse **structural** class of a cell (KISS-CLASSIFY-6.5-0006), one of
/// seven. It is **derived** (§6.5-0015), never supplied: it replaces the 24
/// op-family codes of sk4, which named what the op *was* rather than what the
/// cell *looks like*.
///
/// First match wins: `Ctr` if contraction roles are declared, else `Ndx` if an
/// index role is declared, else `Rdc` if the reduced-axis set is non-empty,
/// else `Ew1`/`Ew2`/`Ew3` for a pointwise cell with one/two/three input
/// operands, else `Oth`. The class is total: there is no "cannot map" case.
///
/// A scan, a softmax and a unary activation over a same-shape input and output
/// derive the **same** class (`Ew1`); telling them apart is the op identity's
/// job, which is why a lookup carries it.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum CellClass {
    /// `ctr` — dense contraction (M/N/K roles declared).
    Ctr,
    /// `ndx` — indexed access (an index-operand role declared).
    Ndx,
    /// `rdc` — reduction (a non-empty reduced-axis set).
    Rdc,
    /// `ew1` — pointwise, one input operand.
    Ew1,
    /// `ew2` — pointwise, two input operands.
    Ew2,
    /// `ew3` — pointwise, three input operands.
    Ew3,
    /// `oth` — none of the above.
    Oth,
}

impl CellClass {
    /// The three-letter token code (§6.5-0006).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ctr => "ctr",
            Self::Ndx => "ndx",
            Self::Rdc => "rdc",
            Self::Ew1 => "ew1",
            Self::Ew2 => "ew2",
            Self::Ew3 => "ew3",
            Self::Oth => "oth",
        }
    }

    /// The class a token code names, or `None` for anything outside the seven —
    /// which includes every retired sk4 op-family code (`gem`, `une`, `red`, …).
    #[must_use]
    pub fn from_code(s: &str) -> Option<Self> {
        Some(match s {
            "ctr" => Self::Ctr,
            "ndx" => Self::Ndx,
            "rdc" => Self::Rdc,
            "ew1" => Self::Ew1,
            "ew2" => Self::Ew2,
            "ew3" => Self::Ew3,
            "oth" => Self::Oth,
            _ => return None,
        })
    }
}

/// How a quantized operand's stored bits become values (KISS-CLASSIFY-6.3-0009a).
/// Keyed from sk5 as the optional last component of the operand's sub-key:
/// linear and codebook are not inter-substitutable. Never inferred from the
/// quantization family.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum DequantForm {
    /// `dl` — an affine map of the stored integer and its block scale.
    Linear,
    /// `dc` — an index into a table of values the stored bits select.
    Codebook,
}

impl DequantForm {
    /// The token spelling (`dl` / `dc`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Linear => "dl",
            Self::Codebook => "dc",
        }
    }
}

/// Whether an operand is read, written, or both (KISS-CLASSIFY-6.6-0014).
///
/// [`OperandRole::Unspecified`] is the pre-sk5 convention — *inputs followed by
/// the output* — and is what [`OperandDesc::new`] produces. A cell whose
/// operands are all `Unspecified` is taken in the order given, the last operand
/// being the output. Any explicit role switches the cell to canonical ordering:
/// inputs and in-place operands in call order, then outputs.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum OperandRole {
    /// No role stated; positional (the last operand is the output).
    #[default]
    Unspecified,
    /// Read only.
    Input,
    /// Written only.
    Output,
    /// Read and written (appears once, as an input).
    InOut,
}

/// One axis of one operand, as a contraction role names it (KISS-CLASSIFY-6.6-0016):
/// `operand` indexes the cell's operands in canonical order (the call order, whenever
/// outputs come last, as in every KISS vector) and `axis` that operand's **own** axis.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct AxisRef {
    /// The operand, in canonical order.
    pub operand: usize,
    /// The axis of that operand, outermost first.
    pub axis: usize,
}

impl AxisRef {
    /// Axis `axis` of operand `operand`.
    #[must_use]
    pub const fn new(operand: usize, axis: usize) -> Self {
        Self { operand, axis }
    }
}

/// Capacity of [`ContractionRoles`]'s batch list: twice [`MAX_RANK`]. A list longer than
/// the frame rank must repeat or overrun an axis, and the first such entry sits at index
/// `MAX_RANK` at the latest, so truncating at this capacity never changes which decline
/// [`BatchRoleDecline`] reports.
const BATCH_CAP: usize = 2 * MAX_RANK;
/// Capacity of [`ContractionRoles`]'s further-K list (KISS 0.24.0 §6.6-0023a): the frame rank.
const K_MORE_CAP: usize = MAX_RANK;

/// The caller-declared **M, N, K and batch axis roles** of a dense contraction
/// (KISS-CLASSIFY-6.6-0016 and -0023). Declared, never inferred from rank, position or
/// extent. M/N/K name an axis of an operand; each batch axis is an **iteration-frame**
/// axis (right-aligned, §6.6-0013). The cell is batched iff the batch list is non-empty.
///
/// Set it on [`CellFacts::contraction_roles`]. Not to be confused with `unpopped::ir::ContractionAxes`,
/// the *op's* per-input axis roles (`FreeM`/`ContractedK`/..): this names the axes of the *key*.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct ContractionRoles {
    /// The M axis.
    pub m: AxisRef,
    /// The N axis.
    pub n: AxisRef,
    /// The K axis.
    pub k: AxisRef,
    /// Further K axes (KISS 0.24.0 §6.6-0023a: K is a role set); see [`Self::with_k_more_axes`].
    k_more: [AxisRef; K_MORE_CAP],
    k_more_len: u8,
    batch: [u8; BATCH_CAP],
    batch_len: u8,
}

impl ContractionRoles {
    /// Roles with no batch axis.
    #[must_use]
    pub const fn new(m: AxisRef, n: AxisRef, k: AxisRef) -> Self {
        Self {
            m,
            n,
            k,
            k_more: [AxisRef::new(0, 0); K_MORE_CAP],
            k_more_len: 0,
            batch: [0; BATCH_CAP],
            batch_len: 0,
        }
    }

    /// Declare **further K axes** beside [`Self::k`] (KISS-CLASSIFY-6.6-0023a, KISS 0.24.0: K is a role set). The K size class
    /// and divisibility then come from the **product** of every declared K extent, each read from its own operand. A further
    /// axis that repeats K, another further axis, M or N, or lies outside its operand, is declined by name
    /// ([`DeriveDecline::ContractionAxisInvalid`]), never silently dropped, so such an entry is kept as given. A list longer
    /// than the capacity is truncated at [`MAX_RANK`] entries (a longer list must repeat an axis of an operand of rank at most
    /// [`MAX_RANK`], which the derivation declines first).
    #[must_use]
    pub fn with_k_more_axes(mut self, axes: &[AxisRef]) -> Self {
        let n = axes.len().min(K_MORE_CAP);
        self.k_more[..n].copy_from_slice(&axes[..n]);
        self.k_more_len = n as u8;
        self
    }

    /// The declared further K axes, in declaration order.
    pub fn k_more_axes(&self) -> impl Iterator<Item = AxisRef> + '_ {
        self.k_more[..usize::from(self.k_more_len)].iter().copied()
    }

    /// The roles of the plain GEMM `[B.., M, K] . [B.., K, N] -> [B.., M, N]` of `rank`
    /// axes per operand, whose `batch` leading axes are batch axes: M is axis `rank - 2` and
    /// K axis `rank - 1` of operand 0, N is axis `rank - 1` of operand 1. This is a
    /// **declaration the caller makes by calling it**, not an inference the keyer draws:
    /// a caller whose operands are laid out otherwise names its own axes.
    #[must_use]
    pub fn gemm(rank: usize, batch: usize) -> Self {
        let axes: Vec<usize> = (0..batch).collect();
        Self::new(
            AxisRef::new(0, rank.saturating_sub(2)),
            AxisRef::new(1, rank.saturating_sub(1)),
            AxisRef::new(0, rank.saturating_sub(1)),
        )
        .with_batch_axes(&axes)
    }

    /// Declare the batch axes, in the order given (a repeat or an out-of-range entry is
    /// kept, so the derivation can decline it by name). An axis past `u8::MAX` is stored
    /// as `u8::MAX`, which is out of range for any frame.
    #[must_use]
    pub fn with_batch_axes(mut self, axes: &[usize]) -> Self {
        let n = axes.len().min(BATCH_CAP);
        for (slot, &a) in self.batch.iter_mut().zip(&axes[..n]) {
            *slot = u8::try_from(a).unwrap_or(u8::MAX);
        }
        self.batch_len = n as u8;
        self
    }

    /// The declared batch axes, in declaration order.
    pub fn batch_axes(&self) -> impl Iterator<Item = usize> + '_ {
        self.batch[..usize::from(self.batch_len)]
            .iter()
            .map(|&a| usize::from(a))
    }
}

/// Why a declared batch-axis role is refused (KISS-CLASSIFY-6.6-0023, §7.1-0002): a
/// malformed hint is never silently ignored or dropped.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BatchRoleDecline {
    /// A batch axis is not an iteration-frame axis.
    AxisOutOfRange,
    /// The same axis is listed twice.
    DuplicateAxis,
    /// A batch axis is also an M, N or K axis.
    OverlapsContractionRole,
    /// A batch axis is absent from the output operand.
    NotInOutput,
    /// A batch axis has an extent below 1.
    NonPositiveExtent,
}

impl BatchRoleDecline {
    /// The spelling in the shared KISS decline vocabulary.
    #[must_use]
    pub const fn wire_name(&self) -> &'static str {
        match self {
            Self::AxisOutOfRange => "BatchAxisOutOfRange",
            Self::DuplicateAxis => "BatchAxisDuplicate",
            Self::OverlapsContractionRole => "BatchAxisOverlapsContractionRole",
            Self::NotInOutput => "BatchAxisNotInOutput",
            Self::NonPositiveExtent => "BatchAxisNonPositiveExtent",
        }
    }
}

/// §6.6-0023: the `b<class>` coordinate from the declared batch axes. Batched **iff**
/// `batch_axes` is non-empty (a declared extent-1 axis is batched); the class is that of
/// the **product** of the batch extents (§6.5-0008, saturating). `frame` are the
/// iteration-frame extents, `mnk` the frame axes M, N, K land on, `out` the frame axes
/// the output covers. The checks run per entry, in this order, so the first malformed
/// entry names the decline.
///
/// A mirror of KISS's `derive_batch_class` (`conformance/src/structure_key.rs`), which is
/// not a published crate; `tests/kiss_derivation_vectors.rs` is what keeps them agreeing.
fn derive_batch_class(
    frame: &[i64],
    batch_axes: &[usize],
    mnk: &[usize],
    out: &[usize],
) -> Result<Option<SizeClass>, BatchRoleDecline> {
    let mut product: i64 = 1;
    for (i, &axis) in batch_axes.iter().enumerate() {
        let extent = *frame.get(axis).ok_or(BatchRoleDecline::AxisOutOfRange)?;
        if batch_axes[..i].contains(&axis) {
            return Err(BatchRoleDecline::DuplicateAxis);
        }
        if mnk.contains(&axis) {
            return Err(BatchRoleDecline::OverlapsContractionRole);
        }
        if !out.contains(&axis) {
            return Err(BatchRoleDecline::NotInOutput);
        }
        if extent < 1 {
            return Err(BatchRoleDecline::NonPositiveExtent);
        }
        product = product.saturating_mul(extent);
    }
    Ok((!batch_axes.is_empty()).then(|| SizeClass::of(product)))
}

/// The caller-declared facts a cell class is derived from
/// (KISS-CLASSIFY-6.6-0012), beside the operand descriptors.
///
/// These are facts **of the invocation**, taken from the op's own declared role
/// and iteration-space facts, not categories; an implementation MUST NOT infer
/// them from bare operand extents. `#[non_exhaustive]`; build with
/// [`CellFacts::new`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct CellFacts {
    /// The M/N/K contraction axis roles are declared (§6.6-0016).
    pub contraction_declared: bool,
    /// An index-operand role is declared (§6.6-0012). Only its presence reaches
    /// the class; the slot is not keyed.
    pub index_declared: bool,
    /// The reduced iteration-frame axes (§6.6-0009), bit `d` for frame axis `d`.
    pub reduced_axes: AxisMask,
    /// A declared accumulator dtype (§6.7-0013), or `None` to accumulate at the
    /// compute dtype. This crate's own policy is "accumulate at the compute
    /// dtype, bit-stable"; a caller whose cell does otherwise must say so, since
    /// a wrong declaration separates keys that should collide.
    pub accumulator: Option<ElementKind>,
    /// The declared math-precision (§6.7-0013).
    pub math_fidelity: MpCode,
    /// Which operand, in canonical order, carries the **weight role** of a
    /// declared contraction (§6.6-0019): the operand whose dtype is the `<wdt>`
    /// coordinate. It is a caller-declared fact and is never inferred from
    /// operand position or dtype. [`derive_structure_key`] declines a declared
    /// contraction that leaves it `None`
    /// ([`DeriveDecline::WeightRoleNotDeclared`]).
    pub weight_operand: Option<usize>,
    /// Which operand, in canonical order, carries the **scale role** of a
    /// quantized weight (§6.6-0022, `sk6`): the operand whose dtype is the
    /// `q<dtype>` coordinate. A caller-declared fact, never inferred from
    /// position or dtype (an `f16` scale is as legitimate as an `f8e8m0` one).
    /// `None` omits the coordinate. An index naming no operand is a caller
    /// error: [`derive_structure_key`] declines it
    /// ([`DeriveDecline::ScaleRoleOutOfRange`]) rather than ignore it.
    pub scale_operand: Option<usize>,
    /// The **M/N/K and batch axis roles** of a declared contraction (§6.6-0016,
    /// §6.6-0023). The contraction field is read from these axes, never from operand
    /// positions; any rank derives; the declared [`accumulator`](Self::accumulator)
    /// (default: operand 0's dtype, §6.7-0006) and [`math_fidelity`](Self::math_fidelity)
    /// are keyed; a malformed role is a typed decline. [`derive_structure_key`] declines a
    /// declared contraction that leaves it `None`
    /// ([`DeriveDecline::ContractionRolesNotDeclared`]), as it does an undeclared weight.
    pub contraction_roles: Option<ContractionRoles>,
    /// The **vector-access byte cap** the key's target declares (KISS-CLASSIFY-6.5-0009(c),
    /// §6.8-0018), or `None` for a target whose namespace declares none: 16 bytes. It is a
    /// property of the target's vocabulary, not of the cell, so a caller reads it from the
    /// namespace document it keys against; `cuda` and `vulkan` declare 16, which moves no key.
    pub vec_cap_bytes: Option<u32>,
}

/// The vector-access byte cap of a target that declares none (§6.8-0018).
pub const DEFAULT_VEC_CAP_BYTES: u32 = 16;

impl CellFacts {
    /// No declared facts: not a contraction, no index role, no reduced axes,
    /// accumulating at the compute dtype with `st`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            contraction_declared: false,
            index_declared: false,
            reduced_axes: AxisMask::EMPTY,
            accumulator: None,
            math_fidelity: MpCode::St,
            weight_operand: None,
            scale_operand: None,
            contraction_roles: None,
            vec_cap_bytes: None,
        }
    }

    /// The facts the pre-sk5 `op: OpCategory` argument implied. This is a bridge
    /// for the legacy entry points, **not** an op-to-class table: only the three
    /// declared facts are read from the op, and the class is still derived from
    /// them and the operands (§6.5-0015). `Indexing`/`Embedding` declare an
    /// index role; `Gemm` declares contraction roles; a keepdim `Reduction`
    /// declares the axes its output folded to size 1.
    #[must_use]
    fn from_op(op: OpCategory, operands: &[OperandDesc]) -> Self {
        let mut f = Self::new();
        f.contraction_declared = matches!(op, OpCategory::Gemm);
        f.index_declared = matches!(op, OpCategory::Indexing | OpCategory::Embedding);
        f.reduced_axes = derive_reduce_axes(op, operands);
        // The bridge DECLARES the weight to be operand 1 (`x @ W`, the rhs).
        // This is the one positional read the legacy `op` argument keeps, so
        // that no existing token changes; a caller whose weight is anywhere else
        // (`W @ x`, a sibling-scale operand order) must use
        // [`derive_structure_key`] and say which operand it is.
        if f.contraction_declared && operands.len() >= 2 {
            f.weight_operand = Some(1);
            // ... and the plain GEMM's roles, accumulator and `<mp>`, as declarations
            // the bridge makes for its caller (this crate's GEMM routing policy: an
            // `f16` contraction accumulates at `f32`, a plain `f32` one permits
            // rounding its inputs, `rm`). Only a cell the positional rank-2/3 deriver
            // accepts gets them; any other keeps no roles and so no `ctr` field, as
            // before.
            if derive_contraction(OpCategory::Gemm, operands, 1).is_some() {
                let rank = operands[0].rank as usize;
                f.contraction_roles = Some(ContractionRoles::gemm(rank, rank - 2));
                let primary = operands[0].dtype;
                f.accumulator = Some(contraction_acc(primary));
                f.math_fidelity = contraction_mp(primary);
            }
        }
        f
    }
}

impl Default for CellFacts {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// The key
// ===========================================================================

/// Per-operand predicate sub-key. One of these is carried for every input and
/// the output.
///
/// Build with [`OperandKey::new`] or [`Default::default`]; the struct is
/// `#[non_exhaustive]` so a future axis can be added without a breaking release.
/// See the note on [`ContractionKey`] for why that reservation is worth the
/// constructor.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct OperandKey {
    /// Memory-layout class.
    pub contig: Contiguity,
    /// Which axes broadcast (stride 0).
    pub bcast: AxisMask,
    /// Achievable vectorized access width.
    pub vec_width: VecWidth,
    /// Innermost-extent divisibility bucket.
    pub inner_div: DivBucket,
    /// `true` if any axis has a negative stride (a flipped / reversed view).
    pub flipped: bool,
    /// The operand's own dtype, canonical (never `F32Strict`): the sixth sub-key component from `sk8` (KISS-CLASSIFY-6.5,
    /// board 444). The first operand's equals the cell's primary dtype.
    pub dtype: ElementKind,
    /// The operand's dequantization form, iff it carries a `quant` record
    /// (keyed from sk5, §6.3-0009a); `None` for every other operand.
    pub dequant: Option<DequantForm>,
}

impl Default for OperandKey {
    /// A contiguous, unbroadcast, scalar-access `f32` sub-key (the first variant of every axis).
    fn default() -> Self {
        Self::new(
            Contiguity::default(),
            AxisMask::default(),
            VecWidth::default(),
            DivBucket::default(),
            false,
            ElementKind::F32,
        )
    }
}

impl OperandKey {
    /// An operand sub-key from its four classified axes, the flip flag and the operand's dtype.
    #[must_use]
    pub const fn new(
        contig: Contiguity,
        bcast: AxisMask,
        vec_width: VecWidth,
        inner_div: DivBucket,
        flipped: bool,
        dtype: ElementKind,
    ) -> Self {
        Self {
            contig,
            bcast,
            vec_width,
            inner_div,
            flipped,
            dtype,
            dequant: None,
        }
    }

    /// This sub-key with a `dequant_form` component (§6.3-0009a).
    #[must_use]
    pub const fn with_dequant(mut self, dequant: DequantForm) -> Self {
        self.dequant = Some(dequant);
        self
    }
}

/// The canonical identity of an input/output layout class.
///
/// Construct via [`structure_key`]. Two layouts that canonicalize to the same
/// `StructureKey` are served by the same specialized kernel. Heap-free and
/// `Copy` so it can be hashed into a dispatch table or an autotuner cache
/// directly; [`StructureKey::to_token`] gives the stable string form used on
/// the telemetry wire.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct StructureKey {
    /// Schema version ([`STRUCTURE_KEY_VERSION`]).
    pub version: u16,
    /// The derived structural class of the cell (§6.5-0015). It replaces the
    /// sk4 `op: OpCategory` field: the token no longer names an op family, so
    /// none can be recovered from it.
    pub cell_class: CellClass,
    /// Primary dtype (operand 0). Mixed-dtype ops fold per-operand dtype in a
    /// follow-up; v1 assumes a uniform operand dtype.
    pub dtype: ElementKind,
    /// The `target_capability` the specialized kernel targets
    /// (KISS-CLASSIFY §6.8) — an interned `<namespace>:<capability-set>` token.
    ///
    /// Was `ArchSku`, a closed four-variant CUDA enum, which could not spell a
    /// `vulkan:`/`rocm:`/`metal:` target at all — so a conforming `vulkan:`
    /// reference vector had to be *excluded* from the cross-project byte-match
    /// rather than matched. [`TargetId`] is a `u16` handle, so the key stays
    /// `Copy` and heap-free while the set of targets becomes open.
    pub target: TargetId,
    /// Offset-arithmetic width.
    pub idx: IdxWidth,
    /// Total-work size class.
    pub work: WorkClass,
    /// Raw iteration rank — the maximum operand rank (for elementwise ops the
    /// operands are rank-aligned, broadcasting via stride 0, so this is the
    /// shared logical rank the strided schedules unravel over). Size-1 squeeze
    /// and contiguous-axis collapse are deferred optimizations.
    pub rank: u8,
    /// Number of valid entries in [`StructureKey::operands`].
    pub n_operands: u8,
    /// Per-operand sub-keys; only `operands[0..n_operands]` are meaningful, the
    /// tail is [`OperandKey::default`] so equal keys hash equal.
    pub operands: [OperandKey; MAX_OPERANDS],
    /// Reduced-axis set for reduction-class ops; [`AxisMask::EMPTY`] otherwise
    /// (always empty in v1).
    pub reduce_axes: AxisMask,
    /// Contraction structure facts ([`ContractionKey`]); `None` for every
    /// non-contraction cell — in which case the token is byte-identical to the
    /// pre-contraction codec.
    pub contraction: Option<ContractionKey>,
    /// The sk4 non-contraction precision coordinate ([`AccMp`]);
    /// `None` on a `gem` cell (which carries [`StructureKey::contraction`]
    /// instead) and on any cell whose accumulator and math-precision both sit at
    /// their defaults. The two precision fields never coexist — see
    /// `carries_contraction_field`.
    ///
    /// A `None` here serializes byte-identically to the pre-sk4 codec (modulo
    /// the §6.1 dtype renames), so the sk4 regen diff is exactly the cells whose
    /// accumulator or precision actually deviates (§6.7-0013 byte-stability).
    pub acc_mp: Option<AccMp>,
}

// ===========================================================================
// Operand description (the minimal projection the key reads)
// ===========================================================================

/// Kind of a symbolic (live-vs-capacity) extent, mirroring FDX `FDXExtent.kind`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SymKind {
    /// A single dynamic scalar bound.
    Scalar,
    /// A `[min, capacity]` range.
    Range,
    /// An affine form `c0 + Σ cᵢ·symᵢ` (e.g. `k_len = cached + new`).
    Affine,
}

/// A symbolic extent on one axis. The axis's *capacity* is its
/// [`OperandDesc::shape`] entry (which keys strides and index width); this flags
/// that the live length is dynamic, which is itself a specialization axis for
/// attention-class ops (static `k_len == capacity` vs dynamic).
///
/// `#[non_exhaustive]` — reserved here rather than later. This type was on the
/// list of key types to reserve before 0.2.0 and was **missed**, which meant
/// adding a field to it would have been a breaking change of its own. It rides
/// this cut, which is the cut it should have ridden: reserving costs nothing
/// while the type is young and costs a major version once it is not. Construct
/// via [`SymExtent::new`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct SymExtent {
    /// Which axis is symbolic.
    pub axis: u8,
    /// The kind of symbolic bound.
    pub kind: SymKind,
}

impl SymExtent {
    /// A symbolic extent on `axis`.
    #[must_use]
    pub const fn new(axis: u8, kind: SymKind) -> Self {
        Self { axis, kind }
    }
}

/// The per-operand description [`structure_key`] is given.
///
/// # Quantization is expressed as a SIBLING OPERAND, not a field here
///
/// This struct used to carry a `quant: Option<QuantFacts>` bundle describing a
/// block's shared scale. sk4 §3.2 settles the model the other way: the **element
/// dtype** and the **block structure** are separate axes, and a block's shared
/// scale is **its own entry in the operand list** — a sibling — not a field
/// hanging off the operand it scales.
///
/// So a Q4 weight is two operands (the packed data, and its scale), while a bare
/// `i4` tensor is one. They differ in the operand list itself, so they cannot
/// derive byte-identical tokens — which is what closes the collision, and it
/// needs no schema event because operands already reach the key. Expressed as a
/// field, they collided: the field was never encoded into the token.
///
/// The field is **removed** rather than deprecated. Keeping a public field that
/// encodes a superseded model is worse than deleting it: a consumer could
/// populate it, get no error, and reasonably believe the key distinguished what
/// they described. Under KISS-CLASSIFY-6.8-0002 (byte-exact matching, subset and
/// implication logic forbidden) that collision does not degrade into a slower
/// correct match — the consumer serves whichever kernel it holds under that
/// token, and two operands with different scale groupings are different math.
/// Proven by `tests/scale_sibling_model.rs`.
///
/// **What it does NOT close — measured, and larger than the design description
/// suggests.** Two residuals, both sk5 items, both pinned in that test as
/// deliberate equalities:
///
/// * **Scale dtype.** The per-operand sub-key carries contiguity, vector width
///   and a divisibility bucket — *not* the operand's dtype. Only operand 0's
///   dtype reaches the token. So an `f8e8m0` MX block scale and an `f16` absmax
///   scale are byte-identical cells despite being different dequant arithmetic.
/// * **Block granularity.** Both buckets that could distinguish the scale's
///   extent saturate — divisibility at `d16`, vector width at `v8` — so any two
///   block counts ≥ 16 collide. That covers every realistic granularity (32, 64,
///   128, 256).
///
/// So the sibling model closes **quantized-vs-bare**, which the field model
/// could not close at all, and leaves the two above. That is a real improvement
/// and less than "most of the collision" — the honest framing, since the first
/// draft of the tests asserted the optimistic reading and failed.
///
/// # `symbolic` is a different situation and stays
///
/// [`SymExtent`] has no superseding model — it is a real future specialization
/// axis (static `k_len == capacity` vs dynamic) with no decided design, and it
/// is still **not encoded into the token**. Two operands differing only in which
/// axis is symbolic produce byte-identical keys, so do not populate it expecting
/// the key to distinguish them. Pinned by
/// `tests/operand_facts_reach_the_key.rs`; closing that gap changes the token
/// grammar and is a schema event, not a patch.
///
/// Owning and `Copy` (inline `[i64; MAX_RANK]` arrays, no lifetimes) so every
/// consumer constructs it by value from whatever tensor or buffer view its own
/// runtime uses. Only `shape[0..rank]` / `strides[0..rank]` are meaningful.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct OperandDesc {
    /// Tensor rank (`≤ MAX_RANK`).
    pub rank: u8,
    /// Per-axis extents (capacity for symbolic axes).
    pub shape: [i64; MAX_RANK],
    /// Per-axis signed element strides. `0` = broadcast, `< 0` = flipped.
    pub strides: [i64; MAX_RANK],
    /// Base/logical operand dtype.
    pub dtype: ElementKind,
    /// Base-pointer alignment in bytes (drives vector width).
    pub align_bytes: u32,
    /// Symbolic-extent facts, if any axis is live-vs-capacity.
    pub symbolic: Option<SymExtent>,
    /// Read/written role (§6.6-0014); [`OperandRole::Unspecified`] by default.
    pub role: OperandRole,
    /// The operand's `dequant_form`, iff it carries a `quant` record
    /// (§6.3-0009a). Keyed from sk5.
    pub dequant_form: Option<DequantForm>,
    /// The element count of one quantization block (the product of the operand's `block_shape`), iff it carries one. Keyed from
    /// `sk8` as the weight's `g16`/`g32` beside a designated scale (§6.6-0022).
    pub block_len: Option<u64>,
}

impl OperandDesc {
    /// Build a plain (non-quant, non-symbolic) operand description from `rank`
    /// extents, strides, dtype, and base-pointer alignment.
    ///
    /// # Panics
    /// Panics if `rank > MAX_RANK` or if `shape`/`strides` are shorter than
    /// `rank`. Callers with statically-valid input use this; a path that reads
    /// an operand shape from a peer uses [`OperandDesc::try_new`] instead.
    #[must_use]
    pub fn new(
        rank: usize,
        shape: &[i64],
        strides: &[i64],
        dtype: ElementKind,
        align_bytes: u32,
    ) -> Self {
        Self::try_new(rank, shape, strides, dtype, align_bytes)
            .expect("OperandDesc::new: rank exceeds MAX_RANK or shape/strides shorter than rank")
    }

    /// Fallible constructor for untrusted or uncertain input: returns `None`
    /// instead of panicking when `rank > MAX_RANK` or when `shape`/`strides` are
    /// shorter than `rank`. Use this on any path that reads an operand shape from
    /// a peer; [`OperandDesc::new`] is the infallible convenience for callers
    /// whose `rank`/slices are statically valid.
    #[must_use]
    pub fn try_new(
        rank: usize,
        shape: &[i64],
        strides: &[i64],
        dtype: ElementKind,
        align_bytes: u32,
    ) -> Option<Self> {
        if rank > MAX_RANK || shape.len() < rank || strides.len() < rank {
            return None;
        }
        let mut s = [0i64; MAX_RANK];
        let mut st = [0i64; MAX_RANK];
        s[..rank].copy_from_slice(&shape[..rank]);
        st[..rank].copy_from_slice(&strides[..rank]);
        Some(Self {
            rank: rank as u8,
            shape: s,
            strides: st,
            dtype,
            align_bytes,
            symbolic: None,
            role: OperandRole::Unspecified,
            dequant_form: None,
            block_len: None,
        })
    }

    /// This operand with a read/written role (§6.6-0014).
    #[must_use]
    pub const fn with_role(mut self, role: OperandRole) -> Self {
        self.role = role;
        self
    }

    /// This operand with a `dequant_form` (§6.3-0009a), marking it as one that
    /// carries a `quant` record.
    #[must_use]
    pub const fn with_dequant_form(mut self, form: DequantForm) -> Self {
        self.dequant_form = Some(form);
        self
    }

    /// This operand with a quantization `block_shape`: the key spells the product of its extents as the weight's block length
    /// (`g16`/`g32`, `sk8`). An empty shape leaves the operand with no block.
    #[must_use]
    pub fn with_block_shape(mut self, block_shape: &[u64]) -> Self {
        self.block_len = if block_shape.is_empty() {
            None
        } else {
            Some(
                block_shape
                    .iter()
                    .fold(1u64, |acc, &e| acc.saturating_mul(e)),
            )
        };
        self
    }

    // NOTE: `from_tensor_ref` (build an OperandDesc from a borrowed device
    // `TensorRef`) moved to `baracuda-kernels-types::operand_desc_ext` as the
    // `OperandDescExt` trait — it needs the device-view `TensorRef`, which stays
    // in the driver-coupled crate. All `OperandDesc` fields are `pub`, so the
    // extension constructs it directly. `OperandDesc::new` (above) is the
    // driver-free constructor callers use here.
}

// ===========================================================================
// Derivation
// ===========================================================================

/// Compute the [`StructureKey`] for an op over its operands on a target arch.
///
/// `operands` is inputs followed by the output; the first operand is treated as
/// the primary (it sets [`StructureKey::dtype`], the work class, and the
/// effective rank). An empty slice yields a rank-0 scalar key.
///
/// This is the single canonical key function — Fuel calls it rather than
/// reimplementing the derivation, so telemetry and the build matrix join on the
/// same token.
///
/// **The `op` argument no longer names a token field.** From sk5 the cell class
/// is *derived* (§6.5-0015) from the operands and three declared facts; `op`
/// only supplies those facts through a bridge (see [`CellFacts`]): `Gemm`
/// declares contraction roles, `Indexing`/`Embedding` an index role, and a
/// keepdim `Reduction` the axes its output folded. A caller that knows its
/// facts should use [`derive_structure_key`], which takes them directly and can
/// also state roles, accumulator and `dequant_form`.
///
/// ⚠️ **Not conformant for four inputs; prefer [`try_structure_key`].** This
/// cannot decline, so it keys what §6.6-0021 / §6.1-0001 / §6.6-0009 require a
/// decline for: a scale-type dtype or a reserved dtype at operand 0, a reduction
/// whose output is collapsed instead of keepdim, and a reduced axis at or past
/// the rank (whose bit it drops). It will be `#[deprecated]` in the release that
/// migrates this workspace's own callers (about 200 sites at 0.14.0). Every
/// other input derives exactly what `try_structure_key` does.
#[must_use]
pub fn structure_key(
    op: OpCategory,
    operands: &[OperandDesc],
    target: impl Into<TargetId>,
) -> StructureKey {
    derive_unchecked(operands, &CellFacts::from_op(op, operands), target.into())
}

/// The canonical operand order (§6.6-0014): inputs and in-place operands in call
/// order, then outputs. A cell whose operands are all [`OperandRole::Unspecified`]
/// is taken as given (inputs followed by the output), borrowed without a copy.
fn canonical_operands(operands: &[OperandDesc]) -> std::borrow::Cow<'_, [OperandDesc]> {
    if operands.iter().all(|o| o.role == OperandRole::Unspecified) {
        return std::borrow::Cow::Borrowed(operands);
    }
    let is_out = |o: &&OperandDesc| o.role == OperandRole::Output;
    let mut v: Vec<OperandDesc> = operands.iter().filter(|o| !is_out(o)).copied().collect();
    v.extend(operands.iter().filter(is_out).copied());
    std::borrow::Cow::Owned(v)
}

/// `(is_input, is_written)` for operand `i` of a canonically-ordered cell.
fn operand_use(operands: &[OperandDesc], i: usize) -> (bool, bool) {
    if operands.iter().all(|o| o.role == OperandRole::Unspecified) {
        // Pre-sk5 convention: the last operand is the output.
        let last = i + 1 == operands.len();
        return (!last, last);
    }
    match operands[i].role {
        // A mixed cell takes an unstated operand as an input.
        OperandRole::Unspecified | OperandRole::Input => (true, false),
        OperandRole::Output => (false, true),
        OperandRole::InOut => (true, true),
    }
}

/// §6.5-0015: the cell class, from the descriptors and the declared facts. The
/// first rule that holds decides; the derivation reads no op name.
fn derive_cell_class(
    operands: &[OperandDesc],
    frame: &Frame,
    facts: &CellFacts,
    contraction_derived: bool,
    reduced: AxisMask,
) -> CellClass {
    // (1) A declared contraction is `ctr` only where its contraction field can
    // be derived; a cell whose field cannot be expressed continues down the
    // rules instead of emitting a `ctr` token with no field to parse (the
    // checked entry point declines it, §6.6-0016).
    if facts.contraction_declared && contraction_derived {
        return CellClass::Ctr;
    }
    // (2) index role, (3) a non-empty reduced-axis set.
    if facts.index_declared {
        return CellClass::Ndx;
    }
    if !reduced.is_empty() {
        return CellClass::Rdc;
    }
    // (4) pointwise: at every frame axis every operand's extent (its own, or 1
    // where it has no such axis) is 1 or the frame extent, and every written
    // operand has exactly the frame extent at every axis and the frame rank.
    let mut n_in = 0usize;
    let mut pointwise = true;
    for (i, o) in operands.iter().enumerate() {
        let (is_in, is_written) = operand_use(operands, i);
        n_in += usize::from(is_in);
        let r = o.rank as usize;
        if is_written && r != frame.rank {
            pointwise = false;
        }
        let off = frame.rank.saturating_sub(r);
        for a in 0..frame.rank {
            let ext = if a < off { 1 } else { o.shape[a - off].max(0) };
            if ext != 1 && ext != frame.extents[a] {
                pointwise = false;
            }
            if is_written && ext != frame.extents[a] {
                pointwise = false;
            }
        }
    }
    match (pointwise, n_in) {
        (true, 1) => CellClass::Ew1,
        (true, 2) => CellClass::Ew2,
        (true, 3) => CellClass::Ew3,
        // (5) includes a pointwise cell with no input operand and one with more
        // than three.
        _ => CellClass::Oth,
    }
}

/// The derivation proper. Never declines: it is what [`structure_key`] always
/// returned, with the sk5 class and facts. The decline checks live in
/// [`check_declines`], which the conformant entry points run first.
/// The index of the output operand of a canonically ordered cell: the first
/// [`OperandRole::Output`] operand, or, when no operand states a role (the pre-sk5
/// convention), the last. `None` when roles are stated and none is an output.
fn output_operand(operands: &[OperandDesc]) -> Option<usize> {
    if operands.iter().all(|o| o.role == OperandRole::Unspecified) {
        return operands.len().checked_sub(1);
    }
    operands.iter().position(|o| o.role == OperandRole::Output)
}

/// The contraction field of a declared contraction. `checked` is the conformant
/// entry point: it requires the weight role and the M/N/K axes. Unchecked (the
/// legacy bridge), an undeclared weight falls back to operand 1.
fn contraction_key(
    operands: &[OperandDesc],
    facts: &CellFacts,
    checked: bool,
) -> Result<ContractionKey, DeriveDecline> {
    let weight = match (facts.weight_operand, checked) {
        (Some(w), _) => w,
        (None, true) => return Err(DeriveDecline::WeightRoleNotDeclared),
        (None, false) => 1,
    };
    match facts.contraction_roles {
        Some(axes) => contraction_from_axes(operands, facts, &axes, weight),
        // Roles are never inferred from position. The unchecked path (the legacy
        // `op` bridge) reaches here only for a cell the bridge declined to give
        // roles, which derives no `ctr` field.
        None if checked => Err(DeriveDecline::ContractionRolesNotDeclared),
        None => Err(DeriveDecline::ContractionOutOfScope),
    }
}

/// The role-driven contraction field (§6.6-0016, -0019, -0022, -0023, §6.7-0006), in the
/// reference deriver's order of refusal: M/N/K axes, the weight then scale slots, the
/// output operand, the batch roles, then the reserved dtypes. The size classes read each
/// role axis's **own** operand extent; the batch class reads the frame.
///
/// `lhs_order` / `rhs_order` are this crate's own layout coordinates (not KISS's, absent
/// from KISS's vectors): read from the operands that carry M and N. A non-packed layout or
/// a non-identity order the token cannot spell at this rank is
/// [`DeriveDecline::ContractionOutOfScope`]. The key says nothing about whether an emitter
/// can bind these axes (the v1 CUDA emitter binds one outermost batch axis): that decline
/// belongs to the emitter, because KISS keys any declared batch axes.
fn contraction_from_axes(
    operands: &[OperandDesc],
    facts: &CellFacts,
    axes: &ContractionRoles,
    weight: usize,
) -> Result<ContractionKey, DeriveDecline> {
    let frame = Frame::of(operands);
    let (m, n, k) = (axes.m, axes.n, axes.k);
    let k_more = distinct_role_axes(axes)?;
    let rank = frame.rank;
    let ((m_ext, m_fr), (n_ext, n_fr)) = (
        role_extent(operands, rank, m)?,
        role_extent(operands, rank, n)?,
    );
    let (k_ext, k_frames) = contracted_extent(operands, rank, (k, &k_more))?;
    let (weight_od, scale_od, out) = designated_operands(operands, facts, weight)?;
    let out_axes: Vec<usize> = (frame.rank - out.rank as usize..frame.rank).collect();
    let batch_axes: Vec<usize> = axes.batch_axes().collect();
    let batch = derive_batch_class(
        &frame.extents[..frame.rank],
        &batch_axes,
        &[&[m_fr, n_fr][..], &k_frames].concat(),
        &out_axes,
    )
    .map_err(DeriveDecline::Batch)?;
    reject_reserved_dtypes([weight_od, out], scale_od)?;

    // This crate's layout coordinates, from the operands that carry M and N.
    let (lhs, rhs) = (&operands[m.operand], &operands[n.operand]);
    let (lhs_order, rhs_order) = spellable_orders((lhs, rhs), batch.is_some())?;

    let primary = operands.first().map_or(ElementKind::F32, |o| o.dtype);
    // §6.1-0016, after the §6.1-0001 reserved checks above so a reserved dtype keeps
    // its own verdict: an MX element is never the accumulator, declared or defaulted.
    let acc_dtype = facts.accumulator.unwrap_or(primary);
    if acc_dtype.is_mx_element() {
        return Err(DeriveDecline::ElementDtypeAsAccumulator { dtype: acc_dtype });
    }
    Ok(ContractionKey {
        m: SizeClass::of(m_ext),
        n: SizeClass::of(n_ext),
        k: SizeClass::of(k_ext),
        k_div: div_bucket(k_ext),
        batch,
        lhs_order,
        rhs_order,
        wdt: canonical_dtype(weight_od.dtype),
        // §6.7-0006: no declared accumulator is the compute dtype, which is operand
        // 0's. In a weight-first call order that is the weight's: declare it.
        acc: canonical_dtype(facts.accumulator.unwrap_or(primary)),
        out: canonical_dtype(out.dtype),
        mp: facts.math_fidelity,
        scale: scale_od.map(|od| od.dtype),
        // sk8 (§6.6-0022): the weight's block length (the product of its `block_shape`) rides beside a designated scale and
        // is a closed set; an operand that declares none, or another length, is a typed decline.
        block: scale_od.map(|_| weight_block(weight_od)).transpose()?,
    })
}

/// The extent of a role axis and the frame axis it lands on (right-aligned in a frame of `frame_rank` axes).
fn role_extent(
    operands: &[OperandDesc],
    frame_rank: usize,
    r: AxisRef,
) -> Result<(i64, usize), DeriveDecline> {
    let o = operands
        .get(r.operand)
        .ok_or(DeriveDecline::ContractionAxisInvalid)?;
    let rank = o.rank as usize;
    if r.axis >= rank {
        return Err(DeriveDecline::ContractionAxisInvalid);
    }
    Ok((o.shape[r.axis], frame_rank - rank + r.axis))
}

/// The K extent, the product of every declared K extent (saturating: a class of `Large` cannot overflow), and the frame axis of
/// each K axis. §6.6-0023a: a further K axis has extent `>= 1`; one that does not is refused by name, before any layout test.
fn contracted_extent(
    operands: &[OperandDesc],
    frame_rank: usize,
    (k, k_more): (AxisRef, &[AxisRef]),
) -> Result<(i64, Vec<usize>), DeriveDecline> {
    let (mut k_ext, k_fr) = role_extent(operands, frame_rank, k)?;
    let mut k_frames = vec![k_fr];
    for x in k_more {
        let (e, f) = role_extent(operands, frame_rank, *x)?;
        if e < 1 {
            return Err(DeriveDecline::ContractionAxisInvalid);
        }
        k_ext = k_ext.saturating_mul(e);
        k_frames.push(f);
    }
    Ok((k_ext, k_frames))
}

/// The weight, the designated scale if any, and the output of a contraction, or the decline of a role that names no operand.
fn designated_operands<'o>(
    operands: &'o [OperandDesc],
    facts: &CellFacts,
    weight: usize,
) -> Result<(&'o OperandDesc, Option<&'o OperandDesc>, &'o OperandDesc), DeriveDecline> {
    let weight_od = operands
        .get(weight)
        .ok_or(DeriveDecline::WeightRoleOutOfRange { index: weight })?;
    let scale_od = facts
        .scale_operand
        .map(|index| {
            operands
                .get(index)
                .ok_or(DeriveDecline::ScaleRoleOutOfRange { index })
        })
        .transpose()?;
    let out = output_operand(operands)
        .map(|i| &operands[i])
        .ok_or(DeriveDecline::ContractionNoOutput)?;
    Ok((weight_od, scale_od, out))
}

/// KISS 0.24.0 §6.6-0023a: K is a role set. The M, N and K axes are distinct, and a further K axis is distinct from them and
/// from every other further K axis; the further K axes, in order, or [`DeriveDecline::ContractionAxisInvalid`].
fn distinct_role_axes(axes: &ContractionRoles) -> Result<Vec<AxisRef>, DeriveDecline> {
    let (m, n, k) = (axes.m, axes.n, axes.k);
    if m == n || m == k || n == k {
        return Err(DeriveDecline::ContractionAxisInvalid);
    }
    let k_more: Vec<AxisRef> = axes.k_more_axes().collect();
    for (i, x) in k_more.iter().enumerate() {
        if *x == m || *x == n || *x == k || k_more[..i].contains(x) {
            return Err(DeriveDecline::ContractionAxisInvalid);
        }
    }
    Ok(k_more)
}

/// This crate's layout order of each of the operands that carry M and N. The token spells an order at rank 3 (batched) or 2 (not)
/// only, so a transposed operand of any other rank is out of scope.
fn spellable_orders(
    (lhs, rhs): (&OperandDesc, &OperandDesc),
    batched: bool,
) -> Result<(LayoutOrder, LayoutOrder), DeriveDecline> {
    let lhs_order = classify_mat_layout(lhs).ok_or(DeriveDecline::ContractionOutOfScope)?;
    let rhs_order = classify_mat_layout(rhs).ok_or(DeriveDecline::ContractionOutOfScope)?;
    let spellable = if batched { 3 } else { 2 };
    for (od, order) in [(lhs, &lhs_order), (rhs, &rhs_order)] {
        if !order.is_identity() && od.rank as usize != spellable {
            return Err(DeriveDecline::ContractionOutOfScope);
        }
    }
    Ok((lhs_order, rhs_order))
}

/// §6.1-0001: the weight and the output may not be a reserved dtype, nor the designated scale.
fn reject_reserved_dtypes(
    operands: [&OperandDesc; 2],
    scale: Option<&OperandDesc>,
) -> Result<(), DeriveDecline> {
    for od in operands {
        if od.dtype.is_reserved() {
            return Err(DeriveDecline::ReservedContractionDtype { dtype: od.dtype });
        }
    }
    if let Some(od) = scale.filter(|od| od.dtype.is_reserved()) {
        return Err(DeriveDecline::ReservedScaleDtype { dtype: od.dtype });
    }
    Ok(())
}

/// sk8 (§6.6-0022): the weight's block length (the product of its `block_shape`) rides beside a designated scale and is a closed
/// set; an operand that declares none, or another length, is a typed decline.
fn weight_block(weight: &OperandDesc) -> Result<BlockLength, DeriveDecline> {
    let len = weight.block_len.ok_or(DeriveDecline::BlockLengthMissing)?;
    BlockLength::from_elements(len).ok_or(DeriveDecline::BlockLengthUnsupported { len })
}

/// The per-operand keys of the first `MAX_OPERANDS` operands, and the index width the furthest offset any of them touches needs.
fn derive_operand_keys(
    operands: &[OperandDesc],
    (frame, reduced_innermost): (&Frame, bool),
    vec_cap: u32,
) -> ([OperandKey; MAX_OPERANDS], IdxWidth) {
    let mut keys = [OperandKey::default(); MAX_OPERANDS];
    let mut max_off: i64 = 0;
    for (slot, od) in keys.iter_mut().zip(operands.iter()).take(MAX_OPERANDS) {
        *slot = derive_operand_key(od, frame, reduced_innermost, vec_cap);
        max_off = max_off.max(max_touched_offset(od));
    }
    let idx = if max_off >= (1i64 << 31) {
        IdxWidth::Idx64
    } else {
        IdxWidth::Idx32
    };
    (keys, idx)
}

fn derive_unchecked(operands: &[OperandDesc], facts: &CellFacts, target: TargetId) -> StructureKey {
    let canon = canonical_operands(operands);
    let operands: &[OperandDesc] = &canon;
    let n = operands.len().min(MAX_OPERANDS);
    let frame = Frame::of(operands);

    // The unchecked path keys what it can and leaves a contraction it cannot
    // derive to the non-`ctr` rules; the conformant entry point has declined it.
    let contraction = if facts.contraction_declared {
        contraction_key(operands, facts, false).ok()
    } else {
        None
    };
    // Bits at or past the rank name no axis; the unchecked path drops them
    // rather than key a set that cannot exist.
    let in_range = AxisMask(facts.reduced_axes.0 & all_axes_mask(frame.rank as u8));
    let class = derive_cell_class(operands, &frame, facts, contraction.is_some(), in_range);
    // §6.6-0017: the reduce field is non-`-` iff the class is `rdc`.
    let reduce_axes = if class == CellClass::Rdc {
        in_range
    } else {
        AxisMask::EMPTY
    };
    // §6.5-0009(b): an operand whose innermost active axis is a reduced axis
    // takes `v1`. The innermost frame axis is `rank - 1`, and every operand's
    // own innermost axis lands there (right alignment, §6.6-0013).
    let reduced_innermost = frame.rank > 0 && reduce_axes.is_set((frame.rank - 1) as u8);

    let vec_cap = facts.vec_cap_bytes.unwrap_or(DEFAULT_VEC_CAP_BYTES);
    let (keys, idx) = derive_operand_keys(operands, (&frame, reduced_innermost), vec_cap);

    // The primary DTYPE is operand-0's (the §6.6-0005 primary-dtype path — the
    // STRUCT keeps the raw dtype, `F32Strict` included, as the in-process
    // MathPrecision carrier; only the TOKEN codec folds it to `f32` per sk3 D4).
    // The WORK class is FRAME-MAX across ALL operands (§6.5-0010/§6.6-0013),
    // NOT operand-0 alone — orthogonal axes, computed from different reads.
    let dtype = operands.first().map_or(ElementKind::F32, |p| p.dtype);
    let work = frame.work_class();
    // Raw iteration rank = the widest operand rank (output rank for elementwise).
    let rank = operands.iter().map(|o| o.rank).max().unwrap_or(0);

    // The non-contraction `(acc + mp)` coordinate (§6.7-0013). A `ctr` cell's
    // precision facts ride the contraction group; the two never coexist.
    let acc_mp = if class == CellClass::Ctr {
        None
    } else {
        AccMp::new(
            dtype,
            facts.accumulator.unwrap_or(dtype),
            facts.math_fidelity,
        )
    };

    StructureKey {
        version: STRUCTURE_KEY_VERSION,
        cell_class: class,
        dtype,
        target,
        idx,
        work,
        rank,
        n_operands: n as u8,
        operands: keys,
        reduce_axes,
        contraction,
        acc_mp,
    }
}

/// The key's canonical dtype: `F32Strict` folds to `F32` (sk3 D4 — the `f32s`
/// token retired from the closed set per §6.1-0005; the strict-vs-TF32 axis is
/// the gem cell's `<mp>` coordinate, derived from the pre-fold dtype). The
/// `F32Strict` Rust type itself stays — it still drives kernel selection and
/// is the derivation INPUT that says "strict SIMT math" on the operand channel.
const fn canonical_dtype(dt: ElementKind) -> ElementKind {
    match dt {
        ElementKind::F32Strict => ElementKind::F32,
        other => other,
    }
}

/// The canonical accumulator lattice for a dense-contraction cell, keyed off
/// the primary (operand-0) dtype: `int8/int4/bin → i32`; `f64 → f64`;
/// everything else (fp8/f16/bf16/f32) `→ f32`. Mirrors
/// `GemmSku::precision_guarantee` (`baracuda-cutlass/src/types.rs`) — the two
/// MUST stay in lock-step, and a provider kernel serving the cell MUST
/// accumulate in this dtype (the KISS-Contract §6.8 `accumulation_type` ↔
/// `<acc>` consistency pin).
const fn contraction_acc(primary: ElementKind) -> ElementKind {
    match primary {
        ElementKind::F64 => ElementKind::F64,
        ElementKind::I8
        | ElementKind::U8
        | ElementKind::I4
        | ElementKind::U4
        | ElementKind::I2
        | ElementKind::U2
        | ElementKind::S1Z4M11
        | ElementKind::B1 => ElementKind::I32,
        _ => ElementKind::F32,
    }
}

/// The gem cell's math-precision coordinate, keyed off the PRE-fold primary
/// dtype. Mirrors the GEMM routing policy `GemmSku::precision_guarantee` pins
/// (`baracuda-cutlass/src/types.rs`): a plain-`F32` GEMM routes through TF32
/// tensor cores (`MathPrecision::Tf32` — reduced mantissa, `rm`), `F32Strict`
/// through SIMT CUDA cores at full binary32 (`MathPrecision::F32` — `st`).
/// Every other element kind multiplies at its declared storage precision (no
/// hidden input rounding) — `st`.
const fn contraction_mp(primary: ElementKind) -> MpCode {
    match primary {
        ElementKind::F32 => MpCode::Rm,
        _ => MpCode::St,
    }
}

/// Classify a contraction operand's storage order from its strides. Returns the
/// permutation `perm` such that role/logical axis `d` reads storage axis `perm[d]`,
/// iff the operand is a PACKED permutation of a contiguous tensor over its
/// NON-broadcast axes (every non-broadcast axis' |stride| equals the product of
/// the non-broadcast extents storage-inner to it). `None` if genuinely non-packed
/// among its non-broadcast axes (arbitrary strides → sub-spec D).
///
/// Stride-0 (broadcast) axes are ADMITTED: they occupy no storage extent, so they
/// are excluded from both the packed check and the running extent product — a
/// GQA broadcast-KV operand (e.g. batch broadcast over `[B,K,N]`) classifies
/// successfully as long as its remaining (real) axes are packed. The storage
/// order this returns is over those non-broadcast axes; a broadcast axis still
/// gets a deterministic (but address-irrelevant) `perm` slot, since the emitter's
/// `operand_stride_binding` filters broadcast axes out before consuming `perm`.
///
/// Role-agnostic: storage order derives from strides alone, so this takes no
/// `AxisRole`/`ContractionRoles` argument (roles enter at the plan/emitter layer).
/// Rank-generic — subsumes both the rank-2 and rank-3 `dense` checks below: a
/// canonical row-major operand's axes already sort into ascending order, so
/// `perm` comes out as the identity permutation (byte-identity with the
/// pre-Task-2 codec for every canonical cell).
fn classify_mat_layout(od: &OperandDesc) -> Option<LayoutOrder> {
    let rank = od.rank as usize;
    // Storage order = axes sorted by descending |stride| (outermost first). A
    // stride-0 (broadcast) axis sorts smallest (innermost). Ties (equal |stride|
    // — extent-1 axes, or multiple stride-0 broadcast axes) break on the axis
    // index so equivalent layouts canonicalize to the SAME order deterministically
    // (a bare `sort_by_key` is already stable, so this only makes the tie-break
    // explicit + robust to a future switch to an unstable sort).
    let mut axes: Vec<usize> = (0..rank).collect();
    axes.sort_by(|&a, &b| {
        core::cmp::Reverse(od.strides[a].abs())
            .cmp(&core::cmp::Reverse(od.strides[b].abs()))
            .then(a.cmp(&b))
    });
    // Verify packed over the non-broadcast axes: walking storage-inner→outer,
    // |stride| must equal the running extent product. Broadcast axes occupy no
    // storage extent, so they are skipped — neither packedness-checked nor
    // multiplied into `acc`.
    let mut acc: i64 = 1;
    for &d in axes.iter().rev() {
        if od.strides[d] == 0 {
            continue; // broadcast axis: no storage extent — not part of the packed layout
        }
        if od.strides[d].abs() != acc {
            return None; // non-packed → decline
        }
        acc = acc.saturating_mul(od.shape[d]);
    }
    // perm[logical d] = storage position of axis d. Here logical == operand axis
    // index; storage position is `axes.iter().position(|&a| a == d)`.
    let mut perm = [0u8; MAX_RANK];
    for (d, p) in perm.iter_mut().enumerate().take(rank) {
        *p = axes.iter().position(|&a| a == d).unwrap() as u8;
    }
    Some(LayoutOrder {
        perm,
        rank: od.rank,
    })
}

/// `true` when a contraction's extra operand is a dense `[N]` per-column bias or a dense
/// row-major `[M,N]` C. A strided or broadcast one would be mis-read by the emitter's
/// hardcoded `in2[col]` / `in2[row*N+col]`, so it declines (an honest miss).
fn extra_operand_ok(op: &OperandDesc, m: i64, n: i64) -> bool {
    match op.rank {
        1 => op.shape[0] == n && op.strides[0] == 1,
        2 => op.shape[0] == m && op.shape[1] == n && op.strides[0] == n && op.strides[1] == 1,
        _ => false,
    }
}

/// [item 10] Derive contraction structure facts for the canonical rank-2
/// row-major dense GEMM cell: `operands = [lhs [M,K], rhs [K,N], out [M,N]]`.
/// `out` stays required-canonical (row-major) in v1 — output views are
/// sub-spec B's scope. `lhs`/`rhs` classify through [`classify_mat_layout`]:
/// a packed transpose/permutation now derives real `lhs_order`/`rhs_order`
/// facts instead of being rejected outright; a genuinely non-packed operand
/// still declines (`None`) to sub-spec D. Any other shape/arity yields `None`
/// — an honest "no contraction facts", never a guess.
fn derive_contraction(
    op: OpCategory,
    operands: &[OperandDesc],
    weight: usize,
) -> Option<ContractionKey> {
    // 3 operands = plain `[lhs, rhs, out]`; 4 = fused bias `[lhs, rhs, bias, out]`
    // (the per-column `[N]` bias the epilogue reads). The bias rides the existing
    // per-operand OperandKey list — it does NOT change the ContractionKey facts
    // (m/n/k/k_div), so the token is codec-compatible (no version bump).
    if op != OpCategory::Gemm || (operands.len() != 3 && operands.len() != 4) {
        return None;
    }
    // The weight is a caller-declared operand, so it is untrusted input: it must
    // name one of the inputs, never a slot past the list and never the output.
    if weight + 1 >= operands.len() {
        return None;
    }
    let has_bias = operands.len() == 4;
    let (lhs, rhs, out) = (&operands[0], &operands[1], &operands[operands.len() - 1]);
    // sk3 precision/compute coordinates (D1+D4+D5). `wdt`/`out` are the
    // canonical operand spellings; `acc`/`mp` derive from the PRE-fold primary
    // dtype (the `F32Strict`-vs-`F32` distinction is exactly the `<mp>` input).
    let (wdt, acc, out_dt, mp) = (
        canonical_dtype(operands[weight].dtype),
        contraction_acc(lhs.dtype),
        canonical_dtype(out.dtype),
        contraction_mp(lhs.dtype),
    );
    // rank-2 = plain `[M,K]·[K,N]`; rank-3 = batched `[B,M,K]·[B,K,N]`. All three
    // core operands (lhs/rhs/out) must share the rank.
    let rank = lhs.rank;
    if rhs.rank != rank || out.rank != rank {
        return None;
    }
    match rank {
        2 => derive_plain_contraction((lhs, rhs, out), operands, (wdt, acc, out_dt, mp)),
        3 => derive_batched_contraction((lhs, rhs, out), has_bias, (wdt, acc, out_dt, mp)),
        _ => None,
    }
}

/// The plain `[M,K]·[K,N] → [M,N]` case of [`derive_contraction`] (a fused bias or a full `C` may be `operands[2]`): the three core
/// operands, the whole operand list, and the `wdt`, `acc`, `out` and `mp` precision coordinates.
fn derive_plain_contraction(
    (lhs, rhs, out): (&OperandDesc, &OperandDesc, &OperandDesc),
    operands: &[OperandDesc],
    (wdt, acc, out_dt, mp): (ElementKind, ElementKind, ElementKind, MpCode),
) -> Option<ContractionKey> {
    let has_bias = operands.len() == 4;
    let (m, k) = (lhs.shape[0], lhs.shape[1]);
    let (k2, n) = (rhs.shape[0], rhs.shape[1]);
    let dense = |o: &OperandDesc| o.strides[0] == o.shape[1] && o.strides[1] == 1;
    if k != k2 || out.shape[0] != m || out.shape[1] != n || !dense(out) {
        return None;
    }
    let lhs_order = classify_mat_layout(lhs)?;
    let rhs_order = classify_mat_layout(rhs)?;
    // A fused bias must be the DENSE per-column `[N]` vector (unit stride,
    // broadcast over M). The emitter reads a hardcoded `in2[col]`, so a
    // strided or broadcast (stride-0) bias would silently mis-read / read
    // out of bounds — decline (honest miss) rather than emit a wrong load.
    // The extra operand is either that bias or a full dense row-major `[M,N]`
    // C the epilogue reads at `[m,n]` (ROADMAP U7 S1a-2). The two key differently
    // through `OperandKey::bcast` (the bias is broadcast over M); any other shape,
    // stride or order declines.
    if has_bias && !extra_operand_ok(&operands[2], m, n) {
        return None;
    }
    Some(ContractionKey {
        m: SizeClass::of(m),
        n: SizeClass::of(n),
        k: SizeClass::of(k),
        k_div: div_bucket(k),
        batch: None,
        lhs_order,
        rhs_order,
        wdt,
        acc,
        out: out_dt,
        mp,
        scale: None,
        block: None,
    })
}

/// The batched `[B,M,K]·[B,K,N] → [B,M,N]` case of [`derive_contraction`]: the three core operands, whether a fused bias came with
/// them, and the `wdt`, `acc`, `out` and `mp` precision coordinates.
fn derive_batched_contraction(
    (lhs, rhs, out): (&OperandDesc, &OperandDesc, &OperandDesc),
    has_bias: bool,
    (wdt, acc, out_dt, mp): (ElementKind, ElementKind, ElementKind, MpCode),
) -> Option<ContractionKey> {
    // Batched `[B,M,K]·[B,K,N] → [B,M,N]`. v1 does not combine batch with a
    // fused bias (a follow-up).
    if has_bias {
        return None;
    }
    let (b, m, k) = (lhs.shape[0], lhs.shape[1], lhs.shape[2]);
    let (b2, k2, n) = (rhs.shape[0], rhs.shape[1], rhs.shape[2]);
    // Dense row-major rank-3: strides `[shape1*shape2, shape2, 1]`.
    let dense3 = |o: &OperandDesc| {
        o.strides[0] == o.shape[1] * o.shape[2] && o.strides[1] == o.shape[2] && o.strides[2] == 1
    };
    if b != b2
        || k != k2
        || out.shape[0] != b
        || out.shape[1] != m
        || out.shape[2] != n
        || !dense3(out)
    {
        return None;
    }
    let lhs_order = classify_mat_layout(lhs)?;
    let rhs_order = classify_mat_layout(rhs)?;
    // The v1 emitter binds the batch axis as the OUTERMOST storage stride
    // (`blockIdx.z`), so `operand_stride_binding` never treats batch as a
    // stride FACTOR (`ext(Batch)` is `unreachable!`). `classify_mat_layout`
    // is role-agnostic and admits any packed permutation, including one that
    // sorts a real batch axis storage-inner — decline that honestly here
    // (sub-spec D) rather than let it reach the emitter's `ext(Batch)` panic.
    // A BROADCAST batch (stride 0) is exempt: the emitter filters bcast axes
    // before the factor loop, so it never reaches `ext(Batch)` either.
    if (lhs.strides[0] != 0 && lhs_order.perm()[0] != 0)
        || (rhs.strides[0] != 0 && rhs_order.perm()[0] != 0)
    {
        return None;
    }
    Some(ContractionKey {
        m: SizeClass::of(m),
        n: SizeClass::of(n),
        k: SizeClass::of(k),
        k_div: div_bucket(k),
        batch: Some(SizeClass::of(b)),
        lhs_order,
        rhs_order,
        wdt,
        acc,
        out: out_dt,
        mp,
        scale: None,
        block: None,
    })
}

/// [item 03] Derive the reduced-axis set for a reduction cell from **keepdim-form**
/// operands: bit `d` is set where the input varies (`shape[d] > 1`) but the output
/// is size-1 (`shape[d] == 1`). This is unambiguous *only* in keepdim form (same
/// rank, reduced axes present as size-1) — a collapsed (rank-reduced) output is
/// un-inferable (input `[2,2,4]` reducing axis 0 vs 1 both give `[2,4]`, byte-
/// identical operands), so it yields `EMPTY` = *undetermined*. Gated on
/// [`OpCategory::Reduction`]: non-reduction ops (and the fused RowReduce family,
/// whose output == input shape leaves no size-1 trace) stay `EMPTY`; those carry
/// the reduced axis explicitly at the seam (item 05). `EMPTY` is thus reserved for
/// "non-reduction / undetermined", never overloaded as a "last-axis" sentinel.
/// See `baracuda:docs/design/axis-role-vocabulary.md` — this is the `{Reduced}` projection.
fn derive_reduce_axes(op: OpCategory, operands: &[OperandDesc]) -> AxisMask {
    if op != OpCategory::Reduction || operands.len() < 2 {
        return AxisMask::EMPTY;
    }
    let input = &operands[0];
    let output = &operands[operands.len() - 1];
    // Keepdim-form precondition: same rank, reduced axes present as size-1.
    if input.rank != output.rank {
        return AxisMask::EMPTY; // collapsed / rank-reduced output ⇒ undetermined
    }
    let mut axes = AxisMask::EMPTY;
    for d in 0..input.rank as usize {
        if input.shape[d] > 1 && output.shape[d] == 1 {
            axes.set(d as u8);
        }
    }
    axes
}

/// Convenience: compute the [`StructureKey`] and return its wire token in one
/// call — the form a caller's trampoline uses to tag a dispatch/miss record or
/// match an FKC `accept` predicate. Equivalent to
/// `structure_key(op, operands, arch).to_token()`.
///
/// This is the **single canonical entry point** for the cross-boundary use: Fuel
/// builds each [`OperandDesc`] from its `FdxOperandDesc` (rank, shape, strides,
/// dtype, alignment — plus quant / symbolic facts when present) and calls this,
/// rather than re-deriving the key, so the build matrix and the runtime lookup
/// join on the same token by construction. (Two Rust projects integrate via this
/// callable directly; an FFI C-ABI trampoline would additionally need the FDX
/// numeric dtype codes — review item E5 — and is deferred to that.)
///
/// ```
/// use unpopped_vocab::{
///     structure_key_token, ArchSku, ElementKind, OpCategory, OperandDesc,
/// };
/// // a [128, 256] row-major f32 (in, in, out) triple for a binary elementwise add.
/// let a = OperandDesc::new(2, &[128, 256], &[256, 1], ElementKind::F32, 256);
/// let token = structure_key_token(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
/// assert!(token.starts_with("sk8|ew2|f32|cuda:sm89|"));
/// ```
///
/// ⚠️ **Not conformant for one input; prefer [`try_structure_key_token`].** This
/// cannot decline. For a scale-type dtype (`f8e8m0`/`f8e6m2`) at operand 0,
/// KISS-CLASSIFY §6.6-0021 requires a decline, and this keys it with the
/// scale's dtype instead. It will be `#[deprecated]` in the release that migrates
/// this workspace's own callers (about 200 sites at 0.14.0). Every other input
/// gives exactly what `try_structure_key_token` does.
#[must_use]
pub fn structure_key_token(
    op: OpCategory,
    operands: &[OperandDesc],
    target: impl Into<TargetId>,
) -> String {
    structure_key(op, operands, target).to_token()
}

/// Why a `structure_key` derivation declined. It is returned by
/// [`try_structure_key`], [`try_structure_key_token`] and
/// [`derive_structure_key`], never by panicking (§6.8-0004).
///
/// `#[non_exhaustive]`: a later clause that adds a derivation-time decline is a
/// new variant, not a breaking change.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeriveDecline {
    /// KISS-CLASSIFY §6.6-0021: operand 0 has a **scale-type** dtype (`f8e8m0`
    /// or `f8e6m2`). `structure_key.dtype` is defined only where operand 0 carries
    /// an element value dtype, so there is no correct primary dtype to emit. A
    /// deriver MUST NOT substitute another operand's dtype or the scale's own
    /// spelling. A scale remains valid in any *other* operand slot (the sk4
    /// sibling model).
    ScaleDtypeAtOperand0 {
        /// The scale dtype found at operand 0.
        dtype: ElementKind,
    },
    /// KISS-CLASSIFY §6.1-0001: operand 0 — the key's dtype position — has a
    /// **reserved** dtype (`f8e4m3fnuz`, `f8e5m2fnuz`). A reserved dtype at a
    /// non-primary operand is not a key position (§6.6-0015) and derives.
    ReservedDtypeAtOperand0 {
        /// The reserved dtype found at operand 0.
        dtype: ElementKind,
    },
    /// KISS-CLASSIFY §6.6-0009: a reduced-axis set is declared but a written
    /// operand is not the iteration rank — a **collapsed** output instead of the
    /// required keepdim form. Input `[2,2,4]` reducing axis 0 and reducing axis 1
    /// both collapse to `[2,4]`, so the set is not recoverable from the operands
    /// and a key would be a guess.
    CollapsedReduction,
    /// KISS-CLASSIFY §6.7-0009 (a key that cannot be derived): a descriptor-only
    /// reduction whose input has an axis of extent `<= 1`. Input `[1,8]` to `[1,1]`
    /// and input `[4,1]` to `[4,1]` leave the same operands whether that axis was
    /// reduced or not, so the reduced set is not recoverable from the descriptor and
    /// a key would be a guess. Declare the reduced axes instead. **Not in KISS's
    /// decline vocabulary**: the wire name is this crate's.
    AmbiguousReduction,
    /// KISS-CLASSIFY §6.6-0009: a reduced axis at or past the iteration rank
    /// names no axis.
    ReducedAxisOutOfRange {
        /// The lowest offending axis.
        axis: u8,
    },
    /// KISS-CLASSIFY §6.6-0016: contraction roles are declared but this cell's
    /// contraction field cannot be derived from its operands (only plain
    /// `[lhs, rhs, out]` and bias `[lhs, rhs, bias, out]` rank-2/3 cells are).
    ContractionOutOfScope,
    /// KISS-CLASSIFY §6.6-0019: contraction roles are declared but the weight
    /// operand is not. `<wdt>` is the weight's dtype, and the weight is not
    /// identified by position or dtype, so a deriver that guessed would emit a
    /// well-formed token naming the wrong type. **Not in KISS's decline
    /// vocabulary**: the wire name is this crate's.
    WeightRoleNotDeclared,
    /// KISS-CLASSIFY §6.6-0022: the declared scale-role operand names no
    /// operand. A caller error that MUST NOT be silently ignored: dropping the
    /// hint would key a quantized cell as if it had no scale. **Not in KISS's
    /// decline vocabulary**: the wire name is this crate's.
    ScaleRoleOutOfRange {
        /// The declared operand index.
        index: usize,
    },
    /// KISS-CLASSIFY §6.1-0001 at the `q<dtype>` position: the declared scale
    /// operand has a **reserved** dtype, which the codec refuses to spell.
    /// The weight's block length (the product of its `block_shape`) is outside the closed set `{16, 32}` the key can spell
    /// (`sk8`, §6.6-0022).
    BlockLengthUnsupported {
        /// The block length in elements.
        len: u64,
    },
    /// A scale operand is designated but the weight declares no `block_shape`, so its block length cannot be keyed (`sk8`,
    /// §6.6-0022).
    BlockLengthMissing,
    /// A non-primary operand has a reserved dtype: from `sk8` each operand's own sub-key carries its dtype, so it declines
    /// (§6.1-0001, §6.6-0007).
    ReservedOperandDtype {
        /// The operand's index.
        index: usize,
        /// The reserved dtype.
        dtype: ElementKind,
    },
    /// A reserved dtype is the designated scale operand's.
    ReservedScaleDtype {
        /// The reserved dtype found at the scale operand.
        dtype: ElementKind,
    },
    /// KISS-CLASSIFY §6.6-0016: contraction roles are declared but the M/N/K axes
    /// are not. They are not identified by operand position, so a deriver that
    /// guessed would emit a well-formed token for the wrong cell. **Not in KISS's
    /// decline vocabulary**: the wire name is this crate's.
    ContractionRolesNotDeclared,
    /// KISS-CLASSIFY §6.6-0016: M, N or K names no operand axis, or two of them
    /// name the same one.
    ContractionAxisInvalid,
    /// KISS-CLASSIFY §6.6-0019: the declared weight operand names no operand.
    WeightRoleOutOfRange {
        /// The declared operand index.
        index: usize,
    },
    /// KISS-CLASSIFY §6.7-0006: a declared contraction has no output operand to
    /// supply `<out>`.
    ContractionNoOutput,
    /// KISS-CLASSIFY §6.6-0023: a malformed batch-axis role.
    Batch(BatchRoleDecline),
    /// KISS-CLASSIFY §6.1-0001 at the `<wdt>` or `<out>` position: the weight or the
    /// output operand has a **reserved** dtype.
    ReservedContractionDtype {
        /// The reserved dtype found.
        dtype: ElementKind,
    },
    /// KISS-CLASSIFY §6.1-0016: an OCP MX **element** dtype would be the cell's
    /// accumulator, either declared or by default (an undeclared contraction
    /// accumulates at operand 0's dtype). Declare an accumulator that is not an MX
    /// element.
    ElementDtypeAsAccumulator {
        /// The MX element dtype that would have been the accumulator.
        dtype: ElementKind,
    },
}

impl DeriveDecline {
    /// This verdict's spelling in the shared KISS decline vocabulary. Exhaustive
    /// on purpose, as [`TokenDecline::wire_name`] is: no catch-all arm.
    #[must_use]
    pub const fn wire_name(&self) -> &'static str {
        match self {
            Self::ScaleDtypeAtOperand0 { .. } => "ScaleDtypeAtOperand0",
            Self::BlockLengthUnsupported { .. } => "BlockLengthUnsupported",
            Self::BlockLengthMissing => "BlockLengthMissing",
            Self::ReservedOperandDtype { .. } => "ReservedDtype",
            Self::ReservedDtypeAtOperand0 { .. } => "ReservedDtype",
            Self::CollapsedReduction => "CollapsedReduction",
            Self::AmbiguousReduction => "AmbiguousReduction",
            Self::ReducedAxisOutOfRange { .. } => "ReducedAxisOutOfRange",
            Self::ContractionOutOfScope => "ContractionOutOfScope",
            Self::WeightRoleNotDeclared => "WeightRoleNotDeclared",
            // KISS spells a weight slot and a scale slot naming no operand alike.
            Self::ScaleRoleOutOfRange { .. } | Self::WeightRoleOutOfRange { .. } => {
                "RoleSlotOutOfRange"
            }
            Self::ReservedScaleDtype { .. } | Self::ReservedContractionDtype { .. } => {
                "ReservedDtype"
            }
            Self::ElementDtypeAsAccumulator { .. } => "ElementDtypeAsAccumulator",
            Self::ContractionRolesNotDeclared => "ContractionRolesNotDeclared",
            Self::ContractionAxisInvalid => "ContractionAxisInvalid",
            Self::ContractionNoOutput => "ContractionNoOutput",
            Self::Batch(b) => b.wire_name(),
        }
    }
}

impl core::fmt::Display for DeriveDecline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ScaleDtypeAtOperand0 { dtype } => write!(
                f,
                "operand 0 has scale-type dtype {dtype:?}, which has no defined \
                 structure_key.dtype (KISS-CLASSIFY §6.6-0021)"
            ),
            Self::ReservedDtypeAtOperand0 { dtype } => write!(
                f,
                "operand 0 has reserved dtype {dtype:?}, which must typed-decline \
                 (KISS-CLASSIFY §6.1-0001)"
            ),
            Self::CollapsedReduction => write!(
                f,
                "a reduced-axis set is declared but a written operand is not the \
                 iteration rank: keepdim form is required (KISS-CLASSIFY §6.6-0009)"
            ),
            Self::AmbiguousReduction => write!(
                f,
                "a descriptor-only reduction has an input axis of extent 1 or less, so the \
                 reduced set cannot be recovered from the operands: declare the reduced \
                 axes (KISS-CLASSIFY §6.7-0009)"
            ),
            Self::ReducedAxisOutOfRange { axis } => write!(
                f,
                "reduced axis {axis} is at or past the iteration rank \
                 (KISS-CLASSIFY §6.6-0009)"
            ),
            Self::ContractionOutOfScope => write!(
                f,
                "contraction roles are declared but the contraction field cannot be \
                 derived from these operands (KISS-CLASSIFY §6.6-0016)"
            ),
            Self::WeightRoleNotDeclared => write!(
                f,
                "contraction roles are declared but the weight operand is not (KISS-CLASSIFY §6.6-0019)"
            ),
            Self::ScaleRoleOutOfRange { index } => write!(
                f,
                "the declared scale operand {index} names no operand (KISS-CLASSIFY §6.6-0022)"
            ),
            Self::BlockLengthMissing => write!(
                f,
                "a scale operand is designated but the weight declares no block_shape (KISS-CLASSIFY §6.6-0022)"
            ),
            Self::ReservedOperandDtype { index, dtype } => write!(
                f,
                "operand {index} has reserved dtype {dtype:?}, which must typed-decline (KISS-CLASSIFY §6.1-0001)"
            ),
            Self::BlockLengthUnsupported { len } => write!(
                f,
                "the weight's block length is {len} elements, outside the closed set {{16, 32}} (KISS-CLASSIFY §6.6-0022)"
            ),
            Self::ReservedScaleDtype { dtype } => write!(
                f,
                "the scale operand has reserved dtype {dtype:?}, which must typed-decline \
                 (KISS-CLASSIFY §6.1-0001)"
            ),
            Self::ContractionRolesNotDeclared => write!(
                f,
                "contraction roles are declared but the M/N/K axes are not (KISS-CLASSIFY §6.6-0016)"
            ),
            Self::ContractionAxisInvalid => write!(
                f,
                "an M, N or K role names no operand axis, or two of them name the same one \
                 (KISS-CLASSIFY §6.6-0016)"
            ),
            Self::WeightRoleOutOfRange { index } => write!(
                f,
                "the declared weight operand {index} names no operand (KISS-CLASSIFY §6.6-0019)"
            ),
            Self::ContractionNoOutput => write!(
                f,
                "a declared contraction has no output operand (KISS-CLASSIFY §6.7-0006)"
            ),
            Self::ElementDtypeAsAccumulator { dtype } => write!(
                f,
                "the accumulator would be the MX element dtype {dtype:?}, which is never an accumulator (KISS-CLASSIFY §6.1-0016); declare a different one"
            ),
            Self::Batch(b) => write!(
                f,
                "malformed batch-axis role {} (KISS-CLASSIFY §6.6-0023)",
                b.wire_name()
            ),
            Self::ReservedContractionDtype { dtype } => write!(
                f,
                "the weight or output operand has reserved dtype {dtype:?}, which must \
                 typed-decline (KISS-CLASSIFY §6.1-0001)"
            ),
        }
    }
}

impl std::error::Error for DeriveDecline {}

/// The declines of §6.1-0001, §6.6-0009, §6.6-0016 and §6.6-0021, in a fixed
/// order. `operands` is canonically ordered.
fn check_declines(operands: &[OperandDesc], facts: &CellFacts) -> Result<(), DeriveDecline> {
    // No let-chain: the declared MSRV is 1.85, and let-chains need 1.88.
    if let Some(
        dtype @ (ElementKind::F8E8M0
        | ElementKind::F8E6M2
        | ElementKind::F8UE4M3
        | ElementKind::F8UE5M3),
    ) = operands.first().map(|o| o.dtype)
    {
        return Err(DeriveDecline::ScaleDtypeAtOperand0 { dtype });
    }
    if let Some(dtype) = operands
        .first()
        .map(|o| o.dtype)
        .filter(|d| d.is_reserved())
    {
        return Err(DeriveDecline::ReservedDtypeAtOperand0 { dtype });
    }
    // sk8: every operand's sub-key carries its own dtype, so a reserved one anywhere declines.
    if let Some((index, dtype)) = operands
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, o)| (i, o.dtype))
        .find(|(_, d)| d.is_reserved())
    {
        return Err(DeriveDecline::ReservedOperandDtype { index, dtype });
    }
    let frame = Frame::of(operands);
    let rank_bits = all_axes_mask(frame.rank as u8);
    if facts.reduced_axes.0 & !rank_bits != 0 {
        let axis = (facts.reduced_axes.0 & !rank_bits).trailing_zeros() as u8;
        return Err(DeriveDecline::ReducedAxisOutOfRange { axis });
    }
    if !facts.reduced_axes.is_empty() {
        let collapsed = (0..operands.len())
            .any(|i| operand_use(operands, i).1 && operands[i].rank as usize != frame.rank);
        if collapsed {
            return Err(DeriveDecline::CollapsedReduction);
        }
    }
    if facts.contraction_declared {
        contraction_key(operands, facts, true)?;
    } else if let Some(dtype) = facts.accumulator.filter(|d| d.is_mx_element()) {
        // §6.1-0016 for the non-contraction `(acc + mp)` field.
        return Err(DeriveDecline::ElementDtypeAsAccumulator { dtype });
    }
    Ok(())
}

/// The **conformant** derivation from explicit declared facts (§6.6-0012).
///
/// Operands are put in canonical order (§6.6-0014) if any carries a role, the
/// cell class is derived from them and `facts` (§6.5-0015), and every decline
/// the spec requires is taken instead of keying.
///
/// # Errors
///
/// A [`DeriveDecline`]: a scale or reserved dtype at operand 0, a collapsed
/// reduction output, a reduced axis out of range, or declared contraction roles
/// whose field cannot be derived.
pub fn derive_structure_key(
    operands: &[OperandDesc],
    facts: &CellFacts,
    target: impl Into<TargetId>,
) -> Result<StructureKey, DeriveDecline> {
    let canon = canonical_operands(operands);
    check_declines(&canon, facts)?;
    Ok(derive_unchecked(&canon, facts, target.into()))
}

/// [`derive_structure_key`], returning the wire token.
///
/// # Errors
///
/// As [`derive_structure_key`].
pub fn derive_structure_key_token(
    operands: &[OperandDesc],
    facts: &CellFacts,
    target: impl Into<TargetId>,
) -> Result<String, DeriveDecline> {
    derive_structure_key(operands, facts, target).map(|k| k.to_token())
}

/// The **conformant** derivation: [`structure_key`], except that it declines
/// where KISS-CLASSIFY requires a decline instead of a key.
///
/// The declines are those of [`DeriveDecline`]. On every input that does not
/// decline, the result is identical to [`structure_key`]'s
/// (`tests/a_scale_dtype_is_never_the_primary_dtype.rs`).
///
/// # Errors
///
/// A [`DeriveDecline`]; see [`derive_structure_key`]. Additionally, an
/// `op == Reduction` cell whose output rank differs from its input's is a
/// [`DeriveDecline::CollapsedReduction`]: it used to derive an empty reduced
/// set and be keyed as a non-reduction, which §6.6-0009 forbids.
/// An `op == Reduction` cell whose input has an axis of extent 1 or less is a
/// [`DeriveDecline::AmbiguousReduction`]: the descriptor alone cannot say whether that
/// axis was reduced.
pub fn try_structure_key(
    op: OpCategory,
    operands: &[OperandDesc],
    target: impl Into<TargetId>,
) -> Result<StructureKey, DeriveDecline> {
    if op == OpCategory::Reduction
        && operands.len() >= 2
        && operands[0].rank != operands[operands.len() - 1].rank
    {
        // Operand 0's dtype declines outrank this one.
        check_declines(operands, &CellFacts::new())?;
        return Err(DeriveDecline::CollapsedReduction);
    }
    if op == OpCategory::Reduction
        && operands.len() >= 2
        && (0..operands[0].rank as usize).any(|d| operands[0].shape[d] <= 1)
    {
        check_declines(operands, &CellFacts::new())?;
        return Err(DeriveDecline::AmbiguousReduction);
    }
    derive_structure_key(operands, &CellFacts::from_op(op, operands), target)
}

/// [`try_structure_key`], returning the wire token. This is the conformant
/// replacement for [`structure_key_token`].
///
/// # Errors
///
/// As [`try_structure_key`].
pub fn try_structure_key_token(
    op: OpCategory,
    operands: &[OperandDesc],
    target: impl Into<TargetId>,
) -> Result<String, DeriveDecline> {
    try_structure_key(op, operands, target).map(|k| k.to_token())
}

/// Innermost non-unit axis of an operand, or `None` if the operand is all
/// size-≤1 axes (a scalar).
fn inner_axis(od: &OperandDesc) -> Option<usize> {
    (0..od.rank as usize).rev().find(|&d| od.shape[d] > 1)
}

/// One operand's sub-key. Two different axis notions feed it, by rule:
///
/// * **Layout tag** uses the innermost active *non-unit* axis (§6.5-0002).
/// * **Vector width and divisibility** read axis `rank − 1`, even at extent `1`
///   or `0` (§6.3-0011: *"no non-unit exclusion"*). Before 0.14.0 one
///   `inner_axis` (extent `> 1`) served both, so `[4,1]` read `d4` off axis 0
///   instead of `da` off axis 1.
///
/// * **The broadcast mask is over the frame** (§6.5-0014 as amended by
///   KISS#519, §6.6-0008, §6.6-0013). Bit `i` is set iff frame axis `i` has
///   extent `> 1` and the operand's stride along it is `0`. A frame axis the
///   operand lacks (right alignment) counts as stride `0`, and an own extent-1
///   stride-0 axis sets its bit when the frame is wider there.
/// * **Everything else reads the operand's own axes**, including the
///   own-axis broadcast that the layout tag (§6.5-0002 step 1) and the vector
///   width (§6.5-0009(a), §6.5-0013) test. A rank-deficient operand is therefore
///   NOT `br` and NOT forced to `v1` merely for lacking a frame axis.
///
/// KISS's first draft of §6.5-0014 padded the *layout* too. That made a rank-3
/// im2col output `br`, so a dense and a strided output shared a token. KISS
/// amended the clause after Unpopped's im2col gate went red on it.
fn derive_operand_key(
    od: &OperandDesc,
    frame: &Frame,
    reduced_innermost: bool,
    vec_cap: u32,
) -> OperandKey {
    let rank = od.rank as usize;

    // OWN-axis broadcast: the operand's own extent-> 1 axes with stride 0. This
    // is what layout and vector width test; it is not the key's mask.
    let mut own_bcast = AxisMask::EMPTY;
    for d in 0..rank {
        if od.shape[d] > 1 && od.strides[d] == 0 {
            own_bcast.set(d as u8);
        }
    }
    let bcast = frame.broadcast_mask(od);
    let flipped = od.strides[..rank].iter().any(|&s| s < 0);

    let contig = classify_contiguity(od, own_bcast, inner_axis(od));
    let innermost = (od.rank as usize).checked_sub(1);
    // §6.5-0009(b): a reduced innermost axis is not a contiguous forward run a
    // vector load can honour, so it derives `v1` before any other test.
    let vec_width = if reduced_innermost {
        VecWidth::Scalar
    } else {
        classify_vec_width(od, innermost, own_bcast, vec_cap)
    };
    let inner_div = match innermost {
        Some(d) => div_bucket(od.shape[d]),
        None => DivBucket::Any,
    };

    OperandKey {
        contig,
        bcast,
        vec_width,
        inner_div,
        flipped,
        dtype: canonical_dtype(od.dtype),
        dequant: od.dequant_form,
    }
}

fn classify_contiguity(od: &OperandDesc, bcast: AxisMask, inner: Option<usize>) -> Contiguity {
    if !bcast.is_empty() {
        return Contiguity::Broadcast;
    }
    let Some(inner) = inner else {
        return Contiguity::Contig; // scalar
    };
    let rank = od.rank as usize;

    // Expected row-major contiguous |stride| per axis (over non-unit axes).
    let mut acc: i64 = 1;
    let mut all_match = true;
    for d in (0..rank).rev() {
        if od.shape[d] <= 1 {
            continue;
        }
        if od.strides[d].abs() != acc {
            all_match = false;
        }
        acc = acc.saturating_mul(od.shape[d]);
    }
    if all_match {
        Contiguity::Contig
    } else if od.strides[inner].abs() == 1 {
        Contiguity::InnerContig
    } else {
        Contiguity::Strided
    }
}

fn classify_vec_width(
    od: &OperandDesc,
    inner: Option<usize>,
    bcast: AxisMask,
    vec_cap: u32,
) -> VecWidth {
    let (Some(inner), Some(dsz)) = (inner, dtype_size_bytes(od.dtype)) else {
        return VecWidth::Scalar;
    };
    // Only forward unit-stride contiguous inner runs vectorize in v1.
    if od.strides[inner] != 1 || !bcast.is_empty() {
        return VecWidth::Scalar;
    }
    let ext = od.shape[inner].max(0) as u64;
    let align = u64::from(od.align_bytes);
    // Zero divides everything, so `align % vbytes == 0` and `ext % v == 0` are
    // vacuously true at 0 and would elect the WIDEST width. §6.5-0009: an
    // unspecified alignment (`0`) MUST derive v1, and so MUST an E = 0 run.
    // (`inner_axis` keeps E < 2 out today; the guard states the rule here
    // rather than relying on that.) Pinned by
    // `tests/zero_is_not_maximally_divisible.rs`.
    if align == 0 || ext == 0 {
        return VecWidth::Scalar;
    }
    let dsz = u64::from(dsz);
    for &v in &[8u64, 4, 2] {
        let vbytes = v * dsz;
        if vbytes <= u64::from(vec_cap) && align % vbytes == 0 && ext % v == 0 {
            return match v {
                8 => VecWidth::V8,
                4 => VecWidth::V4,
                _ => VecWidth::V2,
            };
        }
    }
    VecWidth::Scalar
}

/// §6.5-0012: `d16` iff `E ≥ 16` and `E mod 16 = 0`, … else `da`, which covers
/// odd `E`, `E = 1` and `E = 0`. The `E ≥ L` half is what keeps `0` (divisible by
/// everything) out of `d16`. The per-operand path never passes `E < 2` (it goes
/// through `inner_axis`), but the contraction's K bucket calls this on the raw K
/// extent, so `K = 0` reached the ladder. Pinned by
/// `tests/zero_is_not_maximally_divisible.rs`.
fn div_bucket(extent: i64) -> DivBucket {
    let e = extent.max(0);
    if e == 0 {
        DivBucket::Any
    } else if e % 16 == 0 {
        DivBucket::Div16
    } else if e % 8 == 0 {
        DivBucket::Div8
    } else if e % 4 == 0 {
        DivBucket::Div4
    } else if e % 2 == 0 {
        DivBucket::Div2
    } else {
        DivBucket::Any
    }
}

/// Largest linear element offset the operand can touch (`Σ |strideₐ|·(extₐ−1)`),
/// used to pick the index width.
fn max_touched_offset(od: &OperandDesc) -> i64 {
    let mut off: i64 = 0;
    for d in 0..od.rank as usize {
        let span = od.strides[d]
            .saturating_abs()
            .saturating_mul((od.shape[d] - 1).max(0));
        off = off.saturating_add(span);
    }
    off
}

/// Total-work size class from the **iteration-frame numel** — the per-axis max
/// extent across ALL operands (KISS-CLASSIFY §6.5-0010 / §6.6-0013 FRAME-MAX,
/// the ruled work-class semantics), NOT operand-0's numel and NOT the output
/// frame. The frame extent on axis `d` is `max` over operands of that operand's
/// `shape[d]` (or `1` where `d >= operand.rank`), matching the rank-aligned
/// broadcast frame; its product, thresholded, is the work class.
///
/// This distinguishes a skinny cell whose operand-0 is small but whose frame is
/// large — e.g. a contraction `lhs[8,8]·rhs[8,4096]→out[8,4096]`: operand-0
/// numel is `64` (block), but the frame is `max(8,8,8)·max(8,4096,4096) =
/// 8·4096 = 32768` (grid). Reading operand-0 alone mislabels it block; frame-max
/// (and Fuel's deriver, and the KISS golden) say grid.
///
/// **Operands are RIGHT-aligned** (§6.6-0013): a rank-`r` operand occupies frame
/// axes `[R − r, R − 1]`. Until 0.14.0 this aligned them LEFT, so `[2,64]` with
/// `[64]` counted `64·64 = 4096` (grid) instead of `2·64 = 128` (block). Same-rank
/// cells, the common case, were unaffected. Pinned by
/// `tests/mixed_rank_frames_and_the_innermost_axis.rs`.
struct Frame {
    /// Iteration rank `R`: the widest operand rank (§6.6-0006).
    rank: usize,
    /// Per-axis frame extent: the max over operands present at that axis, after
    /// right alignment. The widest operand covers every axis, so no axis is
    /// left at its initial `0` unless every operand there has extent `0`.
    extents: [i64; MAX_RANK],
}

impl Frame {
    fn of(operands: &[OperandDesc]) -> Self {
        let rank = operands.iter().map(|o| o.rank as usize).max().unwrap_or(0);
        let mut extents = [0i64; MAX_RANK];
        for o in operands {
            let r = o.rank as usize;
            let off = rank - r;
            for d in 0..r {
                extents[off + d] = extents[off + d].max(o.shape[d].max(0));
            }
        }
        Self { rank, extents }
    }

    /// The key's broadcast mask for `od`, in frame coordinates (§6.6-0008 over
    /// the frame, §6.6-0013 right alignment): bit `i` iff frame axis `i` has
    /// extent `> 1` and `od`'s stride there is `0`, an absent axis counting as
    /// stride `0`.
    ///
    /// **An own axis of extent 1 counts as stride 0 whatever stride is
    /// recorded** (KISS-CLASSIFY-6.6-0008, KISS#520, sk5): a size-1 axis is
    /// walked once, so its recorded stride is not a fact about the access. Until
    /// sk5 a non-zero recorded stride left the bit clear, so a keepdim reduction
    /// output `[4,1]` derived `00` where the frame is `[4,8]`.
    fn broadcast_mask(&self, od: &OperandDesc) -> AxisMask {
        let r = od.rank as usize;
        let off = self.rank.saturating_sub(r);
        let mut m = AxisMask::EMPTY;
        for i in 0..self.rank {
            let stride = if i < off || od.shape[i - off] == 1 {
                0
            } else {
                od.strides[i - off]
            };
            if self.extents[i] > 1 && stride == 0 {
                m.set(i as u8);
            }
        }
        m
    }

    fn work_class(&self) -> WorkClass {
        let numel = self.extents[..self.rank]
            .iter()
            .fold(1i64, |n, &e| n.saturating_mul(e));
        if numel <= 32 {
            WorkClass::OneWarp
        } else if numel <= 1024 {
            WorkClass::OneBlock
        } else {
            WorkClass::GridStride
        }
    }
}

/// The §6.1 storage bit width of every dtype, including the three sub-byte
/// ones (`i4`/`u4`/`b1`) that `dtype_size_bytes` treats as byte-undefined.
///
/// This is the single source of truth `dtype_size_bytes` derives from (bytes
/// = bits / 8, `None` below 8) and `tests/kiss_dtype_manifest.rs` checks
/// against the vendored KISS manifest's `storage_bits` field — so a dtype
/// whose NAME matches the ratified table while its WIDTH has silently
/// drifted fails a running assertion instead of passing on spelling alone
/// (KISS-CLASSIFY-6.1-0002).
#[must_use]
pub const fn dtype_storage_bits(dt: ElementKind) -> u32 {
    use ElementKind::{
        B1, Bf16, Bool, Complex64, Complex128, F4E2M1, F6E2M3, F6E3M2, F8E3M4, F8E6M2, F8E8M0,
        F8UE4M3, F8UE5M3, F16, F32, F32Strict, F64, F128, Fp8E4M3B15, Fp8E4M3FN, Fp8E4M3FNUZ,
        Fp8E5M2, Fp8E5M2FNUZ, I2, I4, I8, I16, I32, I64, I128, I256, S1Z4M11, U2, U4, U8, U16, U32,
        U64, U128, U256,
    };
    match dt {
        B1 => 1,
        I2 | U2 => 2,
        S1Z4M11 => 16,
        // MX elements (KISS-CLASSIFY §6.1-0014): 4 and 6 stored bits, sub-byte.
        I4 | U4 | F4E2M1 => 4,
        F6E2M3 | F6E3M2 => 6,
        // The `fnuz` FP8 variants are RESERVED (no computation semantics at this
        // schema version) but their *storage* width is pinned by §6.1 all the
        // same — a reserved dtype is still a known dtype, and answering "how wide
        // is it" is not the same as agreeing to compute with it.
        I8 | U8 | Bool | Fp8E4M3FN | Fp8E5M2 | Fp8E4M3FNUZ | Fp8E5M2FNUZ | F8E8M0 | F8E6M2
        | F8E3M4 | F8UE4M3 | F8UE5M3 | Fp8E4M3B15 => 8,
        F16 | Bf16 | I16 | U16 => 16,
        // U32: 4-byte index dtype (the `indices` operand's vec-width side-channel;
        // never a compute operand). Same width class as I32.
        F32 | F32Strict | I32 | U32 => 32,
        F64 | I64 | U64 | Complex64 => 64,
        Complex128 | F128 | I128 | U128 => 128,
        I256 | U256 => 256,
    }
}

/// Byte size of a byte-addressable dtype, or `None` for sub-byte dtypes (which
/// are treated as non-vectorizable in v1).
fn dtype_size_bytes(dt: ElementKind) -> Option<u32> {
    let bits = dtype_storage_bits(dt);
    if bits < 8 { None } else { Some(bits / 8) }
}

/// The §6.1 numeric kind of a dtype — `"float"`, `"int"`, `"uint"`, `"bool"`,
/// or `"complex"` — spelled to match the vendored KISS manifest's `kind`
/// field exactly, so `tests/kiss_dtype_manifest.rs` can assert it
/// (KISS-CLASSIFY-6.1-0003). The MX scales (`f8e8m0`/`f8e6m2`) are kind
/// `"float"`: unsigned exponent-scales, per §6.1-0013 — the unsigned property
/// is a packing fact, not a distinct kind.
#[must_use]
pub const fn dtype_numeric_kind(dt: ElementKind) -> &'static str {
    use ElementKind::{
        B1, Bf16, Bool, Complex64, Complex128, F4E2M1, F6E2M3, F6E3M2, F8E3M4, F8E6M2, F8E8M0,
        F8UE4M3, F8UE5M3, F16, F32, F32Strict, F64, F128, Fp8E4M3B15, Fp8E4M3FN, Fp8E4M3FNUZ,
        Fp8E5M2, Fp8E5M2FNUZ, I2, I4, I8, I16, I32, I64, I128, I256, S1Z4M11, U2, U4, U8, U16, U32,
        U64, U128, U256,
    };
    match dt {
        F16 | Bf16 | F32 | F32Strict | F64 | Fp8E4M3FN | Fp8E4M3FNUZ | Fp8E5M2 | Fp8E5M2FNUZ
        | F8E8M0 | F8E6M2 | F4E2M1 | F6E2M3 | F6E3M2 | F128 | F8E3M4 | F8UE4M3 | F8UE5M3
        | Fp8E4M3B15 => "float",
        I8 | I16 | I32 | I64 | I2 | I4 | I128 | I256 | S1Z4M11 => "int",
        U8 | U16 | U32 | U64 | U2 | U4 | B1 | U128 | U256 => "uint",
        Bool => "bool",
        Complex64 | Complex128 => "complex",
    }
}

// ===========================================================================
// Token codec
// ===========================================================================

/// Why a `structure_key` token was not honoured.
///
/// Exists because §6.1-0001 requires the reserved-dtype decline to be *distinct*
/// from the unknown-token decline — see [`StructureKey::parse_token`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenDecline {
    /// A dtype position named a spelling that is in the closed vocabulary but
    /// has no computation semantics at this schema version (§6.1-0001).
    ReservedDtype {
        /// The reserved spelling as it appeared in the token.
        spelling: String,
    },
    /// The token is not one this schema version can honour — an unknown
    /// spelling, a retired one, or a malformed field.
    Unrecognized,
    /// A **well-formed** token from a schema version this build does not accept.
    ///
    /// Distinct from [`BadVersionPrefix`](Self::BadVersionPrefix) on purpose, and
    /// distinct from every other decline: this is a *recognized* token, correctly
    /// spelled, that simply belongs to another vocabulary. The caller's move is to
    /// **re-derive** it from the request that produced it — not to reach for a
    /// compatibility path. Carries the version so the diagnosis names it.
    UnsupportedSchemaVersion {
        /// The canonical version the token declared.
        version: u16,
    },
    /// The version field is **malformed** — no `sk` prefix, a non-numeric
    /// remainder, or a non-canonical spelling such as a leading zero (`sk04`) or a
    /// sign (`sk+4`). Not a token at all, as opposed to a token from elsewhere.
    BadVersionPrefix,
    /// The non-contraction `(acc + mp)` field (§6.7-0013) is **malformed** — not
    /// exactly two `/`-parts, or an unrecognized `<mp>` code.
    ///
    /// A contraction-shaped payload on a non-`gem` cell lands here, and that is
    /// the intended verdict rather than a near-miss: at sk4 the tenth slot on a
    /// non-`gem` cell **is** the `(acc + mp)` field, so `ctll/d16/f32/f32/f32/st`
    /// there is a six-part spelling of a two-part field, not a contraction group
    /// that wandered. Declining it as malformed is what stops a positional
    /// decoder from silently reinterpreting one cell's precision facts as
    /// another's geometry.
    BadAccMpField,
    /// The `(acc + mp)` field was spelled with **both slots at their defaults**
    /// (accumulator == compute dtype and `<mp>` == `st`).
    ///
    /// Rule (d) of §6.7-0013: a canonical producer omits the field entirely in
    /// that case (rule (c)), so its presence at default is invalid — the same
    /// token would otherwise have two legal spellings, and two spellings of one
    /// cell is a byte-match failure waiting to happen. Distinct from
    /// [`BadAccMpField`](Self::BadAccMpField): this field is *well-formed*, it
    /// just says nothing, and a producer emitting it has a real bug.
    RedundantAccMpField,
    /// An OCP MX **element** dtype (`f4e2m1`, `f6e2m3`, `f6e3m2`) was spelled in
    /// an accumulator position, in the contraction group's `<acc>` or the
    /// non-contraction `(acc + mp)` field (KISS-CLASSIFY §6.1-0016). The spelling is
    /// recognized and usable elsewhere, so this is neither
    /// [`ReservedDtype`](Self::ReservedDtype) nor [`UnknownDtype`](Self::UnknownDtype).
    ElementDtypeAsAccumulator,
    /// Field 8 spelled a reduced-axis set with the **wrong one** of the four
    /// distinct encodings — an `x<hh>` bitmask naming a set that has a sentinel
    /// (`rall` / `rlast`), or `x00` naming the empty set that is `-`.
    ///
    /// Not pedantry about style. §6.6-0009's `x<hh>` form is **domain-restricted**
    /// to "any reduced-axis set that is neither all-axes nor the lone trailing
    /// axis", so such a spelling is not an instance of the fourth value — it is
    /// outside all four, and §6.7-0005 requires a reader to reject any other
    /// field-8 spelling with a typed decline. The clause's "MUST NOT overload a
    /// single sentinel across two of them" binds the reader that accepts it, not
    /// only the producer that emits it.
    ///
    /// Accepting-and-normalizing instead would make `from_token` → `to_token`
    /// byte-unstable for these tokens, and **a key with two spellings for one
    /// meaning is not an identity** — which is the entire basis for using a
    /// `structure_key` as a cache key. (Ruled by the KISS architect, KISS #160.)
    NonCanonicalReduceField,
    /// The reduce field named an axis set that **cannot exist** at this rank.
    ///
    /// §6.6-0009 splits the malformed reduce-field cases on a real axis: a set
    /// that EXISTS but is spelled non-canonically is
    /// [`NonCanonicalReduceField`](Self::NonCanonicalReduceField); a set that
    /// cannot exist at all is this. The distinction is not cosmetic — the first
    /// tells a producer to re-spell, the second tells it the cell is wrong.
    ///
    /// Two shapes reach it:
    ///
    /// * `rlast` at **rank 0** — there is no trailing axis to name. (Contrast
    ///   `rall` at rank 0, which denotes the empty set: real, but canonically
    ///   spelled `-`.)
    /// * An explicit mask naming an axis beyond the rank, e.g. `x04` (axis 2) on
    ///   a rank-2 cell.
    ///
    /// That second case was **accepted** by this codec until KISS's decline
    /// corpus grew a vector for it, producing a well-formed key over a
    /// nonexistent axis. Worth stating plainly because it is the worst shape a
    /// conformance leg can find: not a wrong decline code, but a wrong *accept*,
    /// which under §6.8-0002's byte-exact matching serves whatever kernel is
    /// filed under that token.
    BadReduceField,
    /// The dtype field named a spelling outside the closed §6.1 set.
    ///
    /// Distinct from [`ReservedDtype`](Self::ReservedDtype) — that is the
    /// §6.1-0001 obligation — and now also distinct from the general
    /// [`Unrecognized`](Self::Unrecognized), because "your dtype vocabulary and
    /// mine differ" and "I could not parse this token" call for different
    /// responses from the sender.
    UnknownDtype,
    /// The cell-class field named a code outside the seven of §6.5-0006 — which
    /// includes every retired sk4 op-family code (`gem`, `une`, `red`, …).
    ///
    /// Split from [`Unrecognized`](Self::Unrecognized) for the same reason and
    /// with a sharper consequence: the class is what **decides which field the
    /// tenth slot is** (§6.7-0013), so failing to recognize it means the token
    /// cannot be interpreted at all rather than merely being unsupported.
    UnknownCellClass,
    /// An operand sub-key has a part count other than five or six (§6.7-0004).
    BadOperandSubKey,
    /// An operand sub-key's sixth part is not `dl` / `dc` (§6.7-0004).
    BadDequantForm,
    /// The reduce field is non-`-` on a cell whose class is not `rdc`
    /// (§6.6-0017).
    ReduceNotGatedToRdc,
    /// The class is `rdc` but the reduce field is `-`: the empty reduced set is
    /// the not-a-reduction case (§6.6-0009, §6.6-0017).
    RdcWithoutReduce,
    /// The contraction field's presence does not match the class: it is present
    /// iff the class is `ctr` (§6.6-0010).
    ContractionPresenceMismatch,
    /// The `gem` contraction group is malformed — a bad math-precision code, a
    /// dtype slot outside the closed set, or too few components.
    ///
    /// The gem-side counterpart of [`BadAccMpField`](Self::BadAccMpField). The
    /// two occupy the same token slot and are told apart by op family, so
    /// reporting them under one name would undo the distinction the dispatch
    /// exists to make.
    BadContractionField,
    /// The operand field lists more than [`MAX_OPERANDS`] operands (§6.4-0002).
    /// A typed decline, never a truncation: two distinct operand lists must not
    /// collapse onto one key.
    TooManyOperands {
        /// How many operands the token listed.
        got: usize,
    },
    /// The first operand sub-key's dtype is not the cell's primary dtype (field 2), from `sk8`.
    PrimaryDtypeMismatch,
    /// A contraction's weight, output or scale dtype is not one any operand sub-key carries (`sk8`).
    OperandDtypeDisagrees,
    /// The weight's block length is missing beside a scale, present without one, or outside `{16, 32}` (`sk8`, §6.6-0022).
    BadBlockLength,
}

impl TokenDecline {
    /// This verdict's spelling in the **shared KISS decline vocabulary** — the
    /// name a cross-implementation conformance artifact carries, as opposed to
    /// this enum's Rust identifier.
    ///
    /// # Why this is a method and not a table in a test
    ///
    /// A byte-match leg has to state its verdicts in the reference artifact's
    /// vocabulary, which means *some* mapping from this enum to those names
    /// exists. Written as a lookup table in a test, that mapping is the one part
    /// of the whole apparatus nothing protects: KISS's generator is guarded by an
    /// exhaustive match, so a new decline variant there is `error[E0004]` before
    /// a wrong artifact can be produced — but a new variant *here* would simply
    /// fall through a table's catch-all and be silently reported under the wrong
    /// name, in a leg report whose numbers would look fine.
    ///
    /// So the mapping lives in the crate that owns the enum, where the match can
    /// be **exhaustive**. Adding a variant to [`TokenDecline`] is a build failure
    /// at this function. `#[non_exhaustive]` blocks an exhaustive match from
    /// outside the crate but not from inside it, which is precisely why a test in
    /// `tests/` could not carry this guarantee and this cannot lose it.
    ///
    /// Deliberately no catch-all arm. Adding one to silence a future build error
    /// would restore exactly the rot this exists to prevent.
    ///
    /// Payloads stay on the variants: [`UnsupportedSchemaVersion`] carries the
    /// version it read, [`ReservedDtype`] the spelling it saw. A wire form that
    /// folded those into the name would be unparseable by the consumer that most
    /// needs them.
    ///
    /// [`UnsupportedSchemaVersion`]: Self::UnsupportedSchemaVersion
    /// [`ReservedDtype`]: Self::ReservedDtype
    #[must_use]
    pub const fn wire_name(&self) -> &'static str {
        match self {
            Self::ReservedDtype { .. } => "ReservedDtype",
            Self::Unrecognized => "Unrecognized",
            Self::UnsupportedSchemaVersion { .. } => "UnsupportedSchemaVersion",
            Self::BadVersionPrefix => "BadVersionPrefix",
            Self::BadAccMpField => "BadAccMpField",
            Self::RedundantAccMpField => "RedundantAccMpField",
            Self::NonCanonicalReduceField => "NonCanonicalReduceField",
            Self::BadReduceField => "BadReduceField",
            Self::UnknownDtype => "UnknownDtype",
            Self::ElementDtypeAsAccumulator => "ElementDtypeAsAccumulator",
            Self::UnknownCellClass => "UnknownCellClass",
            Self::BadOperandSubKey => "BadOperandSubKey",
            Self::BadDequantForm => "BadDequantForm",
            Self::ReduceNotGatedToRdc => "ReduceNotGatedToRdc",
            Self::RdcWithoutReduce => "RdcWithoutReduce",
            Self::ContractionPresenceMismatch => "ContractionPresenceMismatch",
            Self::BadContractionField => "BadContractionField",
            Self::TooManyOperands { .. } => "TooManyOperands",
            Self::PrimaryDtypeMismatch => "PrimaryDtypeMismatch",
            Self::OperandDtypeDisagrees => "OperandDtypeDisagrees",
            Self::BadBlockLength => "BadBlockLength",
        }
    }
}

impl StructureKey {
    /// Encode as the stable string token carried on the telemetry wire.
    /// Round-trips through [`StructureKey::from_token`] for every CANONICAL
    /// key. The one deliberately lossy facet (sk3 D4): an `F32Strict`-keyed
    /// struct spells the canonical `f32` — on a gem cell the strictness
    /// re-surfaces as `<mp>=st`, on a non-gem cell it is out-of-band
    /// (§6.6-0018) — so parsing yields the canonical `F32` twin, which
    /// re-emits the identical token.
    ///
    /// Form: `sk<ver>|<class>|<dtype>|<arch>|<idx>|<work>|r<rank>|<op0>;…|<reduce>`
    /// where each operand is `<contig>/<bcasthex>/<vec>/<div>/<flip>[/<dq>]`; a `ctr`
    /// cell appends the contraction field
    /// `c<m><n><k>/<kdiv>[/b<class>][/ol<digits>][/or<digits>]/<wdt>/<acc>/<out>/<mp>`.
    #[must_use]
    pub fn to_token(&self) -> String {
        let mut ops = String::new();
        for (i, o) in self
            .operands
            .iter()
            .take(self.n_operands as usize)
            .enumerate()
        {
            if i > 0 {
                ops.push(';');
            }
            ops.push_str(&format!(
                "{}/{:02x}/{}/{}/{}/{}",
                contig_code(o.contig),
                o.bcast.0,
                vec_code(o.vec_width),
                div_code(o.inner_div),
                if o.flipped { 'r' } else { 'f' },
                dtype_code(o.dtype),
            ));
            // §6.7-0004: the optional seventh component, iff the operand carries
            // a `quant` record.
            if let Some(d) = o.dequant {
                ops.push('/');
                ops.push_str(d.code());
            }
        }
        let reduce = reduce_field_code(self.reduce_axes, self.rank);
        let mut token = format!(
            "sk{}|{}|{}|{}|{}|{}|r{}|{}|{}",
            self.version,
            self.cell_class.code(),
            dtype_code(self.dtype),
            self.target.as_str(),
            idx_code(self.idx),
            work_code(self.work),
            self.rank,
            ops,
            reduce,
        );
        // The OPTIONAL trailing slot. Which field lives here is decided by the
        // OP FAMILY, never by which struct field happens to be populated —
        // encoder and decoder must agree on that question or a ten-field token
        // round-trips into a different key than it came from. §6.7-0013.
        if !carries_contraction_field(self.cell_class) {
            // Non-`ctr`: the `(acc + mp)` field. Re-derived through `AccMp::new`
            // rather than trusted from the struct, so a caller who hand-built a
            // redundant all-default value cannot make us emit a token that our
            // own decoder is required to reject (rule (d)). Rules (b)/(c): both
            // slots spelled when emitted, nothing at all when not — no `-`, no
            // trailing `|`.
            if let Some(a) = self
                .acc_mp
                .and_then(|a| AccMp::new(self.dtype, a.acc, a.mp))
            {
                token.push_str(&format!("|{}/{}", dtype_code(a.acc), mp_code(a.mp)));
            }
            return token;
        }
        // Contraction facts ride as an OPTIONAL trailing field, emitted only
        // when present — every non-contraction token stays byte-identical to
        // the pre-contraction codec (and the wire stays opaque to Fuel).
        if let Some(c) = self.contraction {
            token.push_str(&format!(
                "|c{}{}{}/{}",
                size_code(c.m),
                size_code(c.n),
                size_code(c.k),
                div_code(c.k_div),
            ));
            // Batched cells append `/b<class>` — conditionally present, BEFORE
            // the precision group (batch is an iteration-structure fact, so it
            // sits with the geometry — sk3 RFC §4.1.2).
            if let Some(b) = c.batch {
                token.push_str(&format!("/b{}", size_code(b)));
            }
            // lhs/rhs `LayoutOrder` (item 1 of the layout/shape ramp): additive
            // like `batch` — emitted only when non-identity, so a canonical
            // (row-major) operand pair adds no token component. Each is
            // independent (only rhs transposed ⇒ only `/or...` appears).
            // Ordered lhs-then-rhs, both after `/b<class>` and before the
            // precision group (geometry facts sit together).
            if !c.lhs_order.is_identity() {
                token.push_str(&format!("/ol{}", order_digits(&c.lhs_order)));
            }
            if !c.rhs_order.is_identity() {
                token.push_str(&format!("/or{}", order_digits(&c.rhs_order)));
            }
            // sk3 (D1+D4+D5): the REQUIRED trailing precision group
            // `/<wdt>/<acc>/<out>/<mp>`. `<mp>` codes never begin with `b`, and
            // no dtype/mp code begins with `ol`/`or` either, so the geometry
            // (batch + order) and precision groups never collide in spelling.
            token.push_str(&format!(
                "/{}/{}/{}/{}",
                dtype_code(c.wdt),
                dtype_code(c.acc),
                dtype_code(c.out),
                mp_code(c.mp),
            ));
            // sk6 (§6.6-0022): the OPTIONAL last coordinate, `/q<dtype>`. `q`
            // begins no dtype, `<mp>`, size or `b<class>` code, so its presence
            // is unambiguous from its final position alone.
            if let Some(s) = c.scale {
                token.push_str(&format!("/q{}", dtype_code(s)));
            }
            // sk8 (§6.6-0022): the block length, last, beside the scale only.
            if let (Some(_), Some(b)) = (c.scale, c.block) {
                token.push('/');
                token.push_str(b.code());
            }
        }
        token
    }

    /// Parse a token, distinguishing a **reserved** decline from an
    /// **unrecognized** one.
    ///
    /// KISS-Classify §6.1-0001 requires that a `structure_key` using a reserved
    /// dtype be "answered with a typed decline (§6.7-0009) **distinct from the
    /// unknown-token decline**". [`StructureKey::from_token`] returns `Option`,
    /// which by construction cannot express that distinction — both declines
    /// collapse to `None`. This is the conformant surface.
    ///
    /// The distinction carries real information for a consumer. *Unrecognized*
    /// means the peer is speaking a vocabulary this reader does not have, so the
    /// reader may be out of date and upgrading could help. *Reserved* means the
    /// vocabulary is shared and agreed, and this member simply has no semantics
    /// at this schema version — upgrading will not help, and the correct response
    /// is to route around the dtype rather than to suspect a version skew.
    ///
    /// # Errors
    ///
    /// [`TokenDecline::ReservedDtype`] if any dtype position names a reserved
    /// spelling; [`TokenDecline::Unrecognized`] for anything else this schema
    /// version cannot honour.
    pub fn parse_token(token: &str) -> Result<StructureKey, TokenDecline> {
        // Version verdicts first, and in this order: a malformed field is "not a
        // token" (a wall), while a canonical field from another schema is a
        // recognized token that must be RE-DERIVED (a signpost). Collapsing them
        // would leave a consumer unable to tell "you sent me garbage" from "you
        // sent me sk3 and I speak sk4".
        match parse_canonical_version(token.split('|').next().unwrap_or("")) {
            Err(()) => return Err(TokenDecline::BadVersionPrefix),
            Ok(v) if v != STRUCTURE_KEY_VERSION => {
                return Err(TokenDecline::UnsupportedSchemaVersion { version: v });
            }
            Ok(_) => {}
        }
        // Scan atoms rather than positions: the reserved spellings are not
        // legitimate anywhere in a token, so finding one as a whole atom is
        // sufficient and cannot false-positive on a substring (`e4m3fn` is a
        // different atom from `e4m3fnuz`, and atom equality keeps them apart).
        for atom in token.split(['|', '/', ';']) {
            if dtype_from_code(atom).is_some_and(ElementKind::is_reserved) {
                return Err(TokenDecline::ReservedDtype {
                    spelling: atom.to_string(),
                });
            }
        }
        // The §6.7-0013 field's own verdicts, which `from_token` cannot express
        // — it returns `Option`, so "malformed", "redundant" and "unknown op
        // code" all collapse to `None`. Reached through the SAME `parse_acc_mp`
        // the strict decode uses, so the reason reported here is by construction
        // the reason the decode actually failed.
        //
        // Dispatch is by op family, as everywhere else. An unparseable op or
        // dtype code falls through untouched: those are `Unrecognized`, and
        // diagnosing the tenth field of a token whose second field is already
        // gibberish would name a symptom instead of the cause.
        let parts: Vec<&str> = token.split('|').collect();

        // Field 8's own verdict, for the same reason: a non-canonical `x<hh>` is
        // a *specific* refusal (§6.6-0009 / §6.7-0005), and collapsing it into
        // `Unrecognized` would tell a producer "I don't know this token" when
        // the truth is "you spelled a set I understand with the wrong one of
        // four encodings" — actionable versus not.
        if let (Some(field), Some(rank)) = (
            parts.get(8),
            parts
                .get(6)
                .and_then(|s| s.strip_prefix('r')?.parse::<u8>().ok()),
        ) {
            parse_reduce_field(field, rank)?;
        }

        // The §6.7-0013 field's own verdicts, which `from_token` cannot express
        // — it returns `Option`, so "malformed", "redundant" and "unknown op
        // code" all collapse to `None`. Reached through the SAME `parse_acc_mp`
        // the strict decode uses, so the reason reported here is by construction
        // the reason the decode actually failed.
        //
        // Dispatch is by op family, as everywhere else. An unparseable op or
        // dtype code falls through untouched: those are `Unrecognized`, and
        // diagnosing the tenth field of a token whose second field is already
        // gibberish would name a symptom instead of the cause.
        //
        // The op family and the primary dtype get their own verdicts first,
        // because they are the two fields whose failure explains everything
        // downstream: the op family decides WHICH field the tenth slot is, so an
        // unrecognized one means the token cannot be interpreted at all rather
        // than merely being unsupported. Only checked once the field count is
        // plausible, so a shapeless string is "not a token" rather than "your op
        // vocabulary differs from mine".
        if parts.len() == 9 || parts.len() == 10 {
            let class = parts
                .get(1)
                .and_then(|s| CellClass::from_code(s))
                .ok_or(TokenDecline::UnknownCellClass)?;
            let dt = parts
                .get(2)
                .and_then(|s| dtype_from_code(s))
                .ok_or(TokenDecline::UnknownDtype)?;
            check_subkeys(parts.get(7).copied().unwrap_or(""), dt)?;
            // §6.6-0017: the reduce field is non-`-` iff the class is `rdc`.
            let reduces = parts.get(8).is_some_and(|f| *f != "-");
            if reduces && class != CellClass::Rdc {
                return Err(TokenDecline::ReduceNotGatedToRdc);
            }
            if !reduces && class == CellClass::Rdc {
                return Err(TokenDecline::RdcWithoutReduce);
            }
            // §6.6-0010: the contraction field is present iff the class is `ctr`.
            let got = parts.get(7).map_or(0, |f| {
                if f.is_empty() {
                    0
                } else {
                    f.split(';').count()
                }
            });
            if got > MAX_OPERANDS {
                return Err(TokenDecline::TooManyOperands { got });
            }
            if class == CellClass::Ctr && parts.len() == 9 {
                return Err(TokenDecline::ContractionPresenceMismatch);
            }

            if let Some(tenth) = parts.get(10 - 1).filter(|_| parts.len() == 10) {
                if carries_contraction_field(class) {
                    attribute_bad_contraction(tenth, parts.get(7).copied().unwrap_or(""))?;
                } else {
                    parse_acc_mp(tenth, dt)?;
                }
            }
        }
        Self::from_token(token).ok_or(TokenDecline::Unrecognized)
    }

    /// Parse a token produced by [`StructureKey::to_token`]. Returns `None` on
    /// any malformed field or an unknown op short-code (a future op category
    /// with no token code assigned).
    #[must_use]
    pub fn from_token(token: &str) -> Option<StructureKey> {
        let parts: Vec<&str> = token.split('|').collect();
        // 9 fields = the base codec; a 10th is the optional contraction field.
        if parts.len() != 9 && parts.len() != 10 {
            return None;
        }
        // Canonical form first, then the ACCEPTED-version check. Before this,
        // the codec accepted any version at all — an `sk4` token decoded happily
        // under the sk3 vocabulary, where `c64` means a pair of f64 rather than a
        // pair of f32. That is the silent cross-vocabulary misdecode
        // §6.7-0014 names, and it was live.
        let version = parse_canonical_version(parts[0]).ok()?;
        if version != STRUCTURE_KEY_VERSION {
            return None;
        }
        let class = CellClass::from_code(parts[1])?;
        let dtype = dtype_from_code(parts[2])?;
        // KISS-Classify §6.1-0001: a RESERVED dtype in ANY dtype position is a
        // typed decline. Recognizing the spelling (above) and refusing the key
        // (here) are two different obligations, and both are required — the
        // spelling must be distinguishable from an unknown token, and the key
        // must not be honoured. See [`StructureKey::parse_token`], which is how
        // a caller tells those two declines apart.
        if dtype.is_reserved() {
            return None;
        }
        let target = TargetId::parse(parts[3]).ok()?;
        let idx = match parts[4] {
            // `ix32`/`ix64` (§6.7-0003), not the `i32`/`i64` dtype spellings.
            "ix32" => IdxWidth::Idx32,
            "ix64" => IdxWidth::Idx64,
            _ => return None,
        };
        let work = match parts[5] {
            "warp" => WorkClass::OneWarp,
            "block" => WorkClass::OneBlock,
            "grid" => WorkClass::GridStride,
            _ => return None,
        };
        let rank: u8 = parts[6].strip_prefix('r')?.parse().ok()?;
        // A rank beyond the ceiling is malformed: downstream consumers index
        // MAX_RANK-sized arrays with it. Typed-decline rather than accept.
        if rank as usize > MAX_RANK {
            return None;
        }

        let mut operands = [OperandKey::default(); MAX_OPERANDS];
        let mut n_operands = 0u8;
        if !parts[7].is_empty() {
            // Reject an over-MAX_OPERANDS list rather than silently truncating it
            // to the first MAX_OPERANDS (which would collapse two distinct operand
            // lists onto one key). The reader parses untrusted wire tokens.
            let fields: Vec<&str> = parts[7].split(';').collect();
            if fields.len() > MAX_OPERANDS {
                return None;
            }
            for (slot, field) in operands.iter_mut().zip(fields) {
                *slot = parse_operand(field)?;
                n_operands += 1;
            }
        }

        let reduce_axes = parse_reduce_field(parts[8], rank).ok()?;
        // §6.6-0017 and §6.6-0010: the reduce field is non-`-` iff `rdc`, and the
        // contraction field is present iff `ctr`.
        if reduce_axes.is_empty() == (class == CellClass::Rdc) {
            return None;
        }
        if (class == CellClass::Ctr) != (parts.len() == 10 && parts[9].starts_with('c')) {
            return None;
        }

        // The tenth field, dispatched by OP FAMILY (§6.7-0013) — mirroring
        // `to_token`. A non-gem cell's tenth field is the `(acc + mp)` field and
        // is never read as a contraction group, so a contraction-shaped payload
        // there declines instead of decoding into geometry facts the cell does
        // not have.
        let acc_mp = match parts.get(9) {
            Some(f) if !carries_contraction_field(class) => Some(parse_acc_mp(f, dtype).ok()?),
            _ => None,
        };
        let contraction = match parts.get(9).filter(|_| carries_contraction_field(class)) {
            None => None,
            Some(f) => {
                // sk3 grammar: `c<m><n><k>/<kdiv>[/b<class>][/ol<digits>]
                // [/or<digits>]/<wdt>/<acc>/<out>/<mp>` — e.g. `ctll/d16/f32/
                // f32/f32/rm`, `ctll/d16/bt/f32/f32/f32/rm`, or
                // `ctll/d16/or10/f32/f32/f32/rm` (rhs transposed, no batch).
                // The precision group is REQUIRED and is always the trailing 4
                // components; the geometry tail between `<kdiv>` and the
                // precision group holds 0-3 OPTIONAL components in the fixed
                // order batch, lhs_order, rhs_order (mirroring emission order)
                // — a component in the wrong slot, or a leftover unrecognized
                // one, is a typed decline, never a silent partial accept.
                let rest = f.strip_prefix('c')?;
                let mut comps: Vec<&str> = rest.split('/').collect();
                // sk6 (§6.6-0022): the optional LAST component `q<dtype>`. At
                // most one is taken; a second one is left behind in the
                // precision group, where it is not an `<mp>` and declines.
                // sk8: the block length `g16`/`g32` is LAST and rides beside the scale only.
                let block = match comps.last().and_then(|c| c.strip_prefix('g')) {
                    Some(n) => {
                        let b = BlockLength::from_elements(n.parse::<u64>().ok()?)?;
                        if n != b.elements().to_string() {
                            return None;
                        }
                        comps.pop();
                        Some(b)
                    }
                    None => None,
                };
                let scale = match comps.last().and_then(|c| c.strip_prefix('q')) {
                    Some(s) => {
                        let dt = reject_reserved(dtype_from_code(s)?)?;
                        comps.pop();
                        Some(dt)
                    }
                    None => None,
                };
                if scale.is_some() != block.is_some() {
                    return None;
                }
                if comps.len() < 6 {
                    return None;
                }
                let prec = &comps[comps.len() - 4..];
                let mut mid = comps[2..comps.len() - 4].iter();
                let mut cur = mid.next();

                let batch = if let Some(comp) = cur {
                    if let Some(b_rest) = comp.strip_prefix('b') {
                        let mut bcs = b_rest.chars();
                        let b = size_from_code(bcs.next()?)?;
                        if bcs.next().is_some() {
                            return None;
                        }
                        cur = mid.next();
                        Some(b)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // A batched cell is rank-3, a plain cell rank-2 (the same rule
                // `derive_contraction` uses) — the rank an absent `/ol`/`/or`
                // must reconstruct as its identity order, so the struct
                // round-trips byte-for-byte through a canonical cell.
                let contraction_rank: u8 = if batch.is_some() { 3 } else { 2 };

                let lhs_order = if let Some(comp) = cur {
                    if let Some(digits) = comp.strip_prefix("ol") {
                        let o = order_from_digits(digits, contraction_rank)?;
                        cur = mid.next();
                        o
                    } else {
                        LayoutOrder::identity(contraction_rank)
                    }
                } else {
                    LayoutOrder::identity(contraction_rank)
                };
                let rhs_order = if let Some(comp) = cur {
                    if let Some(digits) = comp.strip_prefix("or") {
                        let o = order_from_digits(digits, contraction_rank)?;
                        cur = mid.next();
                        o
                    } else {
                        LayoutOrder::identity(contraction_rank)
                    }
                } else {
                    LayoutOrder::identity(contraction_rank)
                };
                // Anything left unconsumed is a malformed/out-of-order geometry
                // component.
                if cur.is_some() {
                    return None;
                }

                let mut cs = comps[0].chars();
                let m = size_from_code(cs.next()?)?;
                let n = size_from_code(cs.next()?)?;
                let k = size_from_code(cs.next()?)?;
                if cs.next().is_some() {
                    return None;
                }
                Some(ContractionKey {
                    m,
                    n,
                    k,
                    k_div: div_from_code(comps[1])?,
                    batch,
                    lhs_order,
                    rhs_order,
                    // §6.1-0001 applies to EVERY dtype position, so the
                    // contraction precision group is guarded exactly like the
                    // top-level dtype: a reserved spelling is recognized by
                    // `dtype_from_code` and refused here.
                    wdt: reject_reserved(dtype_from_code(prec[0])?)?,
                    acc: reject_mx_element(reject_reserved(dtype_from_code(prec[1])?)?)?,
                    out: reject_reserved(dtype_from_code(prec[2])?)?,
                    mp: mp_from_code(prec[3])?,
                    scale,
                    block,
                })
            }
        };

        // sk8: the first operand's dtype is the cell's primary dtype, and a contraction's weight, output and scale dtypes are
        // each one some operand sub-key carries. `parse_token` attributes both before reaching here; the strict decode must
        // refuse the same tokens.
        let carries = |dt: ElementKind| {
            operands[..n_operands as usize]
                .iter()
                .any(|o| canonical_dtype(o.dtype) == canonical_dtype(dt))
        };
        if n_operands > 0 && operands[0].dtype != dtype {
            return None;
        }
        if let Some(c) = contraction {
            if !carries(c.wdt) || !carries(c.out) || c.scale.is_some_and(|s| !carries(s)) {
                return None;
            }
        }

        Some(StructureKey {
            version,
            cell_class: class,
            dtype,
            target,
            idx,
            work,
            rank,
            n_operands,
            operands,
            reduce_axes,
            contraction,
            acc_mp,
        })
    }
}

/// One-letter token code for a [`SizeClass`].
const fn size_code(s: SizeClass) -> char {
    match s {
        SizeClass::Tiny => 't',
        SizeClass::Small => 's',
        SizeClass::Mid => 'm',
        SizeClass::Large => 'l',
    }
}

fn size_from_code(c: char) -> Option<SizeClass> {
    Some(match c {
        't' => SizeClass::Tiny,
        's' => SizeClass::Small,
        'm' => SizeClass::Mid,
        'l' => SizeClass::Large,
        _ => return None,
    })
}

fn div_from_code(s: &str) -> Option<DivBucket> {
    Some(match s {
        "d16" => DivBucket::Div16,
        "d8" => DivBucket::Div8,
        "d4" => DivBucket::Div4,
        "d2" => DivBucket::Div2,
        "da" => DivBucket::Any,
        _ => return None,
    })
}

/// Encode a [`LayoutOrder`]'s permutation as the token's `<digits>` component
/// — one decimal digit per axis. `MAX_RANK` (8) keeps every value a single
/// digit (0-7), so no separator between axes is needed.
fn order_digits(o: &LayoutOrder) -> String {
    o.perm().iter().map(u8::to_string).collect()
}

/// Decode a token's `<digits>` component (the [`order_digits`] encoding) back
/// into a [`LayoutOrder`] for an operand of rank `expect_rank`. This parses an
/// UNTRUSTED wire token, so it fully validates that the digits form a true
/// permutation of `0..expect_rank` and returns `None` otherwise — a malformed
/// order (wrong digit count for the contraction's rank, an out-of-range digit,
/// or a duplicate) would build an inconsistent key that later panics when the
/// emitter indexes `perm()[d]` past the operand's axes. Rejects, rather than
/// panicking on the `[u8; MAX_RANK]` write, on:
/// - a non-digit character;
/// - a digit count `!= expect_rank` (a rank-2 order inside a rank-3 cell, etc.);
/// - a digit `>= expect_rank` (out of range for a `0..rank` permutation);
/// - a repeated digit (not a permutation).
fn order_from_digits(s: &str, expect_rank: u8) -> Option<LayoutOrder> {
    let n = s.chars().count();
    let rank = expect_rank as usize;
    if n == 0 || n > MAX_RANK || n != rank {
        return None;
    }
    let mut perm = [0u8; MAX_RANK];
    let mut seen: u16 = 0; // bitset of digits already used — rejects duplicates
    for (i, ch) in s.chars().enumerate() {
        let d = ch.to_digit(10)? as u8;
        if (d as usize) >= rank {
            return None; // out of range for a 0..rank permutation
        }
        let bit = 1u16 << d;
        if seen & bit != 0 {
            return None; // duplicate digit → not a permutation
        }
        seen |= bit;
        perm[i] = d;
    }
    Some(LayoutOrder::from_perm(&perm[..n]))
}

#[cfg(test)]
mod contraction_key_tests {
    use super::*;
    use crate::{ArchSku, ElementKind, OpCategory};

    /// Canonical rank-2 dense matmul key (dense row-major lhs/rhs/out) — the
    /// exact operand shapes/strides of [`gemm_rank2_dense_derives_and_round_trips`],
    /// factored out so layout-order tests can build on it.
    fn sample_matmul_key() -> StructureKey {
        let lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[4096, 4096], &[4096, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89)
    }

    #[test]
    fn layout_order_eq_and_hash_are_padding_invariant() {
        // `identity(2)` fills the WHOLE [u8; MAX_RANK] array ([0,1,2,3,4,5,6,7]);
        // `from_perm(&[0,1])` fills only perm[..2] and leaves the tail zeroed
        // ([0,1,0,0,0,0,0,0]). Both spell the same logical rank-2 identity
        // permutation and MUST compare/hash equal — a derived Eq/Hash over the
        // full array would wrongly treat them as distinct, which would silently
        // break ContractionKey dispatch-table dedup (it derives Eq/Hash and
        // embeds LayoutOrder).
        use std::collections::HashSet;
        let a = LayoutOrder::identity(2);
        let b = LayoutOrder::from_perm(&[0, 1]);
        assert_eq!(
            a, b,
            "identity(2) and from_perm(&[0,1]) are the same logical permutation"
        );
        let mut set = HashSet::new();
        assert!(set.insert(a), "first insert always succeeds");
        assert!(
            !set.insert(b),
            "b must hash+eq into a's bucket — inserting it must be a no-op"
        );
        assert_eq!(
            set.len(),
            1,
            "padding-invariant Eq/Hash collapse both to one entry"
        );
    }

    #[test]
    fn contraction_layout_order_lhs_only_transposed_round_trips() {
        // lhs storage order [1,0], rhs stays identity → only `/ol10` appears.
        let canon = sample_matmul_key();
        let mut lhs_trans = canon;
        lhs_trans.contraction.as_mut().unwrap().lhs_order = LayoutOrder::from_perm(&[1, 0]);
        let tok = lhs_trans.to_token();
        assert!(tok.contains("/ol10"), "transposed lhs emits /ol10: {tok}");
        assert!(
            !tok.contains("/or"),
            "rhs stays identity, no /or component: {tok}"
        );
        assert_eq!(
            StructureKey::from_token(&tok).unwrap(),
            lhs_trans,
            "lhs-only transposed round-trips"
        );
    }

    #[test]
    fn contraction_layout_order_batch_and_both_orders_round_trip() {
        // Same batched shapes as `gemm_batched_derives_and_round_trips_with_batch_class`,
        // with BOTH operands additionally transposed — batch + lhs_order +
        // rhs_order all present together in the token's geometry tail.
        let lhs = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let rhs = OperandDesc::new(
            3,
            &[8, 4096, 4096],
            &[4096 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let out = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let mut k = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = k.contraction.as_mut().expect("batched gemm derives facts");
        assert_eq!(c.batch, Some(SizeClass::Tiny));
        c.lhs_order = LayoutOrder::from_perm(&[0, 2, 1]);
        c.rhs_order = LayoutOrder::from_perm(&[1, 0, 2]);
        let tok = k.to_token();
        assert!(
            tok.ends_with("|ctll/d16/bt/ol021/or102/f32/f32/f32/rm"),
            "batch, lhs_order, rhs_order all present in the fixed order: {tok}"
        );
        assert_eq!(
            StructureKey::from_token(&tok),
            Some(k),
            "batch + both orders round-trip together"
        );
    }

    #[test]
    fn from_token_declines_reordered_and_duplicated_layout_order_components() {
        let base = "sk8|ctr|f32|cuda:sm89|ix32|grid|r2|\
                    co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-";
        // `/or...` before `/ol...` violates the fixed emission order (batch,
        // then lhs_order, then rhs_order) the position-driven parser walks —
        // it must decline rather than silently accept an out-of-order
        // geometry tail.
        assert_eq!(
            StructureKey::from_token(&format!("{base}|ctll/d16/or10/ol10/f32/f32/f32/rm")),
            None,
            "reordered or-before-ol declines"
        );
        // A duplicated `/ol...` component: the second one is unconsumed
        // leftover after the (single) lhs_order slot is filled — declines.
        assert_eq!(
            StructureKey::from_token(&format!("{base}|ctll/d16/ol10/ol10/f32/f32/f32/rm")),
            None,
            "duplicated ol component declines"
        );
    }

    #[test]
    fn from_token_declines_malformed_order_digits() {
        // A valid order component's digits must be a TRUE permutation of the
        // contraction's `0..rank`. `from_token` parses an untrusted wire token, so
        // malformed digits must decline rather than build an inconsistent key that
        // panics when the emitter indexes `perm()[d]`.
        let r2 = "sk8|ctr|f32|cuda:sm89|ix32|grid|r2|\
                  co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-";
        // out-of-range digit (7 >= rank 2)
        assert_eq!(
            StructureKey::from_token(&format!("{r2}|ctll/d16/or77/f32/f32/f32/rm")),
            None,
            "out-of-range order digit declines"
        );
        // duplicate digit — not a permutation
        assert_eq!(
            StructureKey::from_token(&format!("{r2}|ctll/d16/or00/f32/f32/f32/rm")),
            None,
            "duplicate order digit declines"
        );
        // digit count != contraction rank (3 digits in a rank-2 cell)
        assert_eq!(
            StructureKey::from_token(&format!("{r2}|ctll/d16/or102/f32/f32/f32/rm")),
            None,
            "order digit-count must match rank-2"
        );
        // A rank-3 (batched) cell with a rank-2 (2-digit) order — the `/bt/ol10`
        // case: a rank-2 LayoutOrder inside a rank-3 contraction would later panic
        // at `perm()[2]`. Must decline on the digit-count/rank mismatch.
        let r3 = "sk8|ctr|f32|cuda:sm89|ix32|grid|r3|\
                  co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-";
        assert_eq!(
            StructureKey::from_token(&format!("{r3}|ctll/d16/bt/ol10/f32/f32/f32/rm")),
            None,
            "a 2-digit order in a rank-3 batched cell declines"
        );
        // Guard against over-rejection: a genuine 2-digit permutation still parses
        // in a rank-2 cell, and a genuine 3-digit one in a rank-3 batched cell.
        assert!(
            StructureKey::from_token(&format!("{r2}|ctll/d16/or10/f32/f32/f32/rm")).is_some(),
            "a valid 2-digit permutation order still parses (rank-2)"
        );
        assert!(
            StructureKey::from_token(&format!("{r3}|ctll/d16/bt/or201/f32/f32/f32/rm")).is_some(),
            "a valid 3-digit permutation order still parses (rank-3 batched)"
        );
    }

    #[test]
    fn contraction_layout_order_token_is_additive() {
        // A canonical rank-2 matmul key: both orders identity → token unchanged.
        let canon = sample_matmul_key();
        let tok_canon = canon.to_token();
        assert!(
            !tok_canon.contains("/ol") && !tok_canon.contains("/or"),
            "identity layout must emit no order component: {tok_canon}"
        );
        assert_eq!(
            StructureKey::from_token(&tok_canon).unwrap(),
            canon,
            "canonical round-trips"
        );

        // A transposed-rhs key: rhs storage order [1,0] → adds `/or10`, round-trips.
        let mut trans = canon;
        trans.contraction.as_mut().unwrap().rhs_order = LayoutOrder::from_perm(&[1, 0]);
        let tok_trans = trans.to_token();
        assert!(
            tok_trans.contains("/or10"),
            "transposed rhs emits /or10: {tok_trans}"
        );
        assert_eq!(
            StructureKey::from_token(&tok_trans).unwrap(),
            trans,
            "transposed round-trips"
        );
        assert_ne!(tok_trans, tok_canon, "transposed cell re-keys");
    }

    #[test]
    fn gemm_rank2_dense_derives_and_round_trips() {
        // Skinny decode cell: [8,4096]·[4096,4096] → [8,4096].
        let lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[4096, 4096], &[4096, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = k.contraction.expect("gemm cell derives contraction facts");
        assert_eq!(c.m, SizeClass::Tiny);
        assert_eq!(c.n, SizeClass::Large);
        assert_eq!(c.k, SizeClass::Large);
        assert_eq!(c.k_div, DivBucket::Div16);
        // sk3 precision coordinates: plain-F32 operands derive the TF32-routed
        // cell (f32 weight/out, f32 accumulator, reduced-mantissa math).
        assert_eq!(c.wdt, ElementKind::F32);
        assert_eq!(c.acc, ElementKind::F32);
        assert_eq!(c.out, ElementKind::F32);
        assert_eq!(c.mp, MpCode::Rm);
        let tok = k.to_token();
        assert!(
            tok.ends_with("|ctll/d16/f32/f32/f32/rm"),
            "optional trailing field carries the required precision group: {tok}"
        );
        assert_eq!(StructureKey::from_token(&tok), Some(k), "round-trips");
    }

    #[test]
    fn derive_contraction_accepts_transposed_rhs() {
        // rhs logical [K,N]=[16,4] but physically stored [N,K]: K unit-stride,
        // N strided by k=16 → transposed. lhs canonical [M,K].
        let lhs = OperandDesc::new(2, &[8, 16], &[16, 1], ElementKind::F32, 256); // [M,K] row-major
        let rhs = OperandDesc::new(2, &[16, 4], &[1, 16], ElementKind::F32, 256); // [K,N] but N strided by k=16, K unit → transposed store
        let out = OperandDesc::new(2, &[8, 4], &[4, 1], ElementKind::F32, 256); // [M,N] row-major
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = key
            .contraction
            .expect("transposed rhs must still be a contraction");
        assert!(c.lhs_order.is_identity(), "canonical lhs stays identity");
        assert_eq!(c.rhs_order.perm(), &[1, 0], "transposed rhs order = [1,0]");
    }

    #[test]
    fn derive_contraction_declines_nonpacked() {
        // rhs with a stride that is neither unit nor an extent-product of the other axis
        // (a genuine non-packed slice) → declines to sub-spec D (None).
        let lhs = OperandDesc::new(2, &[8, 16], &[16, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[16, 4], &[9, 1], ElementKind::F32, 256); // K-stride 9 ≠ n(=4), N-stride 1 → non-packed
        let out = OperandDesc::new(2, &[8, 4], &[4, 1], ElementKind::F32, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        assert!(
            key.contraction.is_none(),
            "non-packed operand declines in v1 (sub-spec D)"
        );
    }

    #[test]
    fn derive_contraction_accepts_broadcast_batch_rhs() {
        // Batched matmul, rhs KV broadcast over the batch/head axis (stride 0):
        // GQA broadcast-KV. lhs [B,M,K] real batch; rhs [B,K,N] with B broadcast.
        let lhs = OperandDesc::new(3, &[2, 8, 16], &[8 * 16, 16, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(3, &[2, 16, 4], &[0, 4, 1], ElementKind::F32, 256); // B stride 0
        let out = OperandDesc::new(3, &[2, 8, 4], &[8 * 4, 4, 1], ElementKind::F32, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = key
            .contraction
            .expect("broadcast-batch rhs must still derive a contraction");
        // Hand-trace (rhs strides [0,4,1]): sort desc |stride| -> axes=[1,2,0]
        // (axis1 stride 4, axis2 stride 1, axis0 stride 0). Walk reversed
        // [0,2,1]: d=0 (axis0, stride 0) -> skipped (broadcast). d=2 (axis2,
        // stride 1): |1|==acc(1) ok, acc=1*shape[2]=4. d=1 (axis1, stride 4):
        // |4|==acc(4) ok, acc=4*shape[1]=64. No decline -> admitted.
        // perm[0]=pos(axis0 in [1,2,0])=2; perm[1]=pos(axis1)=0;
        // perm[2]=pos(axis2)=1 -> perm=[2,0,1].
        assert_eq!(
            c.rhs_order.perm(),
            &[2, 0, 1],
            "broadcast-batch rhs storage order"
        );
        // lhs is a real (non-broadcast) canonical batched operand -> identity order.
        assert!(c.lhs_order.is_identity(), "real-batch lhs stays identity");
    }

    #[test]
    fn derive_contraction_broadcast_batch_rhs_round_trips() {
        let lhs = OperandDesc::new(3, &[2, 8, 16], &[8 * 16, 16, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(3, &[2, 16, 4], &[0, 4, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(3, &[2, 8, 4], &[8 * 4, 4, 1], ElementKind::F32, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        assert!(
            key.contraction.is_some(),
            "broadcast-batch rhs derives a contraction"
        );
        // The rhs operand's bcast mask marks axis 0 (batch broadcast) — an
        // existing, already-tokenized per-operand class (item 03/OperandKey).
        assert!(
            key.operands[1].bcast.is_set(0),
            "rhs operand carries the /bcast mask for axis 0"
        );
        let tok = key.to_token();
        assert!(
            tok.contains("/or"),
            "non-identity rhs order emits an /or component: {tok}"
        );
        assert_eq!(
            StructureKey::from_token(&tok),
            Some(key),
            "broadcast-batch rhs round-trips: both /or (order) and /bcast (mask) survive"
        );
    }

    #[test]
    fn classify_mat_layout_broadcast_admission_is_byte_identical_for_canonical_cells() {
        // Rank-2: same fixture and pinned token suffix as
        // `gemm_rank2_dense_derives_and_round_trips` — no stride-0 axis anywhere,
        // so the new broadcast skip never fires and the token must be unchanged.
        let canon2 = sample_matmul_key();
        let tok2 = canon2.to_token();
        assert!(
            tok2.ends_with("|ctll/d16/f32/f32/f32/rm"),
            "rank-2 canonical token unchanged by broadcast admission: {tok2}"
        );
        // Rank-3: same fixture and pinned token suffix as
        // `gemm_batched_derives_and_round_trips_with_batch_class`.
        let lhs = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let rhs = OperandDesc::new(
            3,
            &[8, 4096, 4096],
            &[4096 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let out = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let canon3 = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let tok3 = canon3.to_token();
        assert!(
            tok3.ends_with("|ctll/d16/bt/f32/f32/f32/rm"),
            "rank-3 canonical token unchanged by broadcast admission: {tok3}"
        );
    }

    #[test]
    fn derive_contraction_declines_nonpacked_among_nonbroadcast_axes() {
        // rhs [2,16,4] broadcast batch (stride 0) but K-stride 9 != n(=4) among
        // the non-broadcast axes -> genuinely non-packed there. Broadcast
        // admission must not accidentally admit this: still declines.
        let lhs = OperandDesc::new(3, &[2, 8, 16], &[8 * 16, 16, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(3, &[2, 16, 4], &[0, 9, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(3, &[2, 8, 4], &[8 * 4, 4, 1], ElementKind::F32, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        assert!(
            key.contraction.is_none(),
            "broadcast admission must not admit an operand non-packed among its non-broadcast axes"
        );
    }

    #[test]
    fn derive_contraction_declines_batch_inner_packed_layout() {
        // A PACKED batched operand that stores the batch axis storage-INNER (not
        // outermost) is out of v1 scope: the emitter binds batch as blockIdx.z
        // (outermost), so a batch-inner batch would reach ext(Batch)'s
        // `unreachable!`. classify_mat_layout is role-agnostic and ADMITS it
        // (packed), so derive_contraction must decline it honestly (sub-spec D)
        // rather than let it reach the emitter's panic.
        //
        // lhs [B,M,K]=[2,8,16] strides [16,32,1]: storage order M-outer (32),
        // batch-middle (16), K-inner (1). classify is packed (max offset
        // 7*32+1*16+15 = 255 < 256) and yields perm=[1,0,2] — batch (axis 0) at
        // storage position 1, NOT 0 — so the guard declines. rhs/out canonical.
        let lhs = OperandDesc::new(3, &[2, 8, 16], &[16, 32, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(3, &[2, 16, 4], &[16 * 4, 4, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(3, &[2, 8, 4], &[8 * 4, 4, 1], ElementKind::F32, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        assert!(
            key.contraction.is_none(),
            "a packed-but-batch-inner batched operand must decline (else it panics at the emitter's ext(Batch))"
        );
    }

    #[test]
    fn gemm_strict_and_tf32_f32_cells_hold_distinct_tokens_via_mp() {
        // The D4/D1 collision fix: SIMT-f32 (F32Strict operands, full binary32)
        // and TF32-f32 (plain F32 operands, reduced mantissa) are numerically
        // and determinism-distinct cells — under sk2 the `f32s` dtype spelling
        // was their only discriminator; under sk3 BOTH spell dtype `f32` and
        // the `<mp>` coordinate separates them.
        let mk = |dt| {
            let lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], dt, 256);
            let rhs = OperandDesc::new(2, &[4096, 4096], &[4096, 1], dt, 256);
            let out = OperandDesc::new(2, &[8, 4096], &[4096, 1], dt, 256);
            structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89)
        };
        let strict = mk(ElementKind::F32Strict);
        let tf32 = mk(ElementKind::F32);
        // The STRUCT keeps `F32Strict` (the in-process MathPrecision carrier —
        // plan/kernel selection reads it); only the TOKEN folds to `f32`.
        assert_eq!(strict.dtype, ElementKind::F32Strict);
        let (st_tok, rm_tok) = (strict.to_token(), tf32.to_token());
        assert!(!st_tok.contains("f32s"), "no f32s spelling: {st_tok}");
        assert!(
            st_tok.starts_with("sk8|ctr|f32|"),
            "strict cell spells the canonical f32 dtype: {st_tok}"
        );
        assert!(
            st_tok.ends_with("|ctll/d16/f32/f32/f32/st"),
            "strict cell = f32-primary + st: {st_tok}"
        );
        assert!(
            rm_tok.ends_with("|ctll/d16/f32/f32/f32/rm"),
            "TF32 cell = f32-primary + rm: {rm_tok}"
        );
        assert_ne!(st_tok, rm_tok, "the sk2 f32s collision is fixed by <mp>");
        // The plain-F32 key round-trips exactly; the strict key parses to its
        // CANONICAL twin (dtype `f32`, identical contraction incl. `mp=st`)
        // that re-emits the identical token — token-level round-trip holds,
        // and the strictness facet survives on the wire via `<mp>` alone.
        assert_eq!(StructureKey::from_token(&rm_tok), Some(tf32));
        let twin = StructureKey::from_token(&st_tok).expect("st token parses");
        assert_eq!(twin.dtype, ElementKind::F32);
        assert_eq!(twin.contraction, strict.contraction);
        assert_eq!(twin.to_token(), st_tok, "canonical twin re-emits the token");
    }

    #[test]
    fn gemm_mixed_fp8_cells_hold_distinct_tokens_via_wdt_and_out() {
        // The RFC §2 motivating collision: a mixed-input FP8 GEMM and a
        // homogeneous one previously derived byte-identical tokens (the key
        // spelled only operand-0's dtype). sk3's `<wdt>`/`<out>` disambiguate,
        // and the FP8 spellings are variant-explicit (`e4m3fn`, bare `e5m2`).
        let lhs = |dt| OperandDesc::new(2, &[8, 4096], &[4096, 1], dt, 256);
        let rhs = |dt| OperandDesc::new(2, &[4096, 4096], &[4096, 1], dt, 256);
        let out = |dt| OperandDesc::new(2, &[8, 4096], &[4096, 1], dt, 256);
        let mixed = structure_key(
            OpCategory::Gemm,
            &[
                lhs(ElementKind::Fp8E4M3FN),
                rhs(ElementKind::Fp8E5M2),
                out(ElementKind::F32),
            ],
            ArchSku::Sm89,
        );
        let homog = structure_key(
            OpCategory::Gemm,
            &[
                lhs(ElementKind::Fp8E4M3FN),
                rhs(ElementKind::Fp8E4M3FN),
                out(ElementKind::F16),
            ],
            ArchSku::Sm89,
        );
        let (mt, ht) = (mixed.to_token(), homog.to_token());
        assert!(
            mt.starts_with("sk8|ctr|f8e4m3fn|"),
            "variant-explicit: {mt}"
        );
        assert!(
            mt.ends_with("|ctll/d16/f8e5m2/f32/f32/st"),
            "mixed cell spells its e5m2 weight + f32 out: {mt}"
        );
        assert!(
            ht.ends_with("|ctll/d16/f8e4m3fn/f32/f16/st"),
            "homogeneous cell spells its e4m3fn weight + f16 out: {ht}"
        );
        assert_ne!(mt, ht, "the sk2 FP8 collision is fixed by <wdt>/<out>");
        assert_eq!(StructureKey::from_token(&mt), Some(mixed));
        assert_eq!(StructureKey::from_token(&ht), Some(homog));
    }

    #[test]
    fn from_token_declines_sk2_shaped_and_malformed_gem_precision_groups() {
        let base = "sk8|ctr|f32|cuda:sm89|ix32|grid|r2|\
                    co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-";
        // The precision group is REQUIRED for an sk3 gem cell: the sk2 shapes
        // (`c<mnk>/<kdiv>` and `c<mnk>/<kdiv>/b<class>`) are typed declines.
        assert_eq!(StructureKey::from_token(&format!("{base}|ctll/d16")), None);
        assert_eq!(
            StructureKey::from_token(&format!("{base}|ctll/d16/bt")),
            None
        );
        // 7 components whose third is NOT `b<class>` — malformed.
        assert_eq!(
            StructureKey::from_token(&format!("{base}|ctll/d16/f32/f32/f32/st/st")),
            None
        );
        // Retired / renamed / reserved dtype spellings inside the precision
        // group are typed declines: `f32s` (D4), bare `e4m3` (renamed
        // `e4m3fn`), and the reserved-unused AMD `e4m3fnuz`.
        for wdt in ["f32s", "e4m3", "e4m3fnuz"] {
            assert_eq!(
                StructureKey::from_token(&format!("{base}|ctll/d16/{wdt}/f32/f32/st")),
                None,
                "retired/unknown wdt spelling must decline: {wdt}"
            );
        }
        // An unknown mp code declines (future `rm10`/`rm7` are additive-later).
        assert_eq!(
            StructureKey::from_token(&format!("{base}|ctll/d16/f32/f32/f32/rm10")),
            None
        );
        // The `f32s` retirement also holds at the token's DTYPE field.
        let f32s_dtype = "sk8|ctr|f32s|cuda:sm89|ix32|grid|r2|\
                          co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-|ctll/d16/f32/f32/f32/st";
        assert_eq!(StructureKey::from_token(f32s_dtype), None);
    }

    #[test]
    fn gemm_bias_dense_derives_but_strided_or_broadcast_bias_declines() {
        let lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[4096, 4096], &[4096, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        // A DENSE per-column [N] bias (unit stride) derives — the bias does not
        // change the ContractionKey facts (token stays `ctll/d16`).
        let bias = OperandDesc::new(1, &[4096], &[1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::Gemm, &[lhs, rhs, bias, out], ArchSku::Sm89);
        assert!(k.contraction.is_some(), "dense bias cell derives facts");
        assert!(
            k.to_token().ends_with("|ctll/d16/f32/f32/f32/rm"),
            "bias unchanged token"
        );
        // A STRIDED bias (every-other element) declines: the emitter reads a
        // hardcoded in2[col], so a non-unit stride would silently mis-read.
        let strided = OperandDesc::new(1, &[4096], &[2], ElementKind::F32, 256);
        let ks = structure_key(OpCategory::Gemm, &[lhs, rhs, strided, out], ArchSku::Sm89);
        assert!(ks.contraction.is_none(), "strided bias must decline");
        // A BROADCAST bias (stride 0) declines: in2[col] over 0..N would read past
        // a 1-element allocation (OOB device read).
        let bcast = OperandDesc::new(1, &[4096], &[0], ElementKind::F32, 256);
        let kb = structure_key(OpCategory::Gemm, &[lhs, rhs, bcast, out], ArchSku::Sm89);
        assert!(kb.contraction.is_none(), "broadcast bias must decline");
    }

    #[test]
    fn gemm_batched_derives_and_round_trips_with_batch_class() {
        // [8,8,4096]·[8,4096,4096] → [8,8,4096] (B/M Tiny).
        let lhs = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let rhs = OperandDesc::new(
            3,
            &[8, 4096, 4096],
            &[4096 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let out = OperandDesc::new(
            3,
            &[8, 8, 4096],
            &[8 * 4096, 4096, 1],
            ElementKind::F32,
            256,
        );
        let k = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = k.contraction.expect("batched gemm derives facts");
        assert_eq!(c.batch, Some(SizeClass::Tiny));
        let tok = k.to_token();
        assert!(
            tok.ends_with("|ctll/d16/bt/f32/f32/f32/rm"),
            "batched token carries /b<class> BEFORE the precision group: {tok}"
        );
        assert_eq!(
            StructureKey::from_token(&tok),
            Some(k),
            "batched round-trips"
        );
        // A genuinely non-packed rank-3 lhs still declines (Task 2: only a PACKED
        // permutation now derives lhs_order/rhs_order — arbitrary strides still
        // decline to sub-spec D). Note strides `[1, 8, 64]` would NOT qualify as
        // "non-dense" any more: axis0 stride 1, axis1 stride 8 (=shape[0]),
        // axis2 stride 64 (=shape[0]*shape[1]) is a valid packed permutation
        // that Task 2 now accepts — this fixture instead perturbs the middle
        // stride (9, not 8) so it fails the packed check.
        let nd = OperandDesc::new(3, &[8, 8, 4096], &[1, 9, 64], ElementKind::F32, 256);
        let knd = structure_key(OpCategory::Gemm, &[nd, rhs, out], ArchSku::Sm89);
        assert!(
            knd.contraction.is_none(),
            "genuinely non-packed rank-3 declines"
        );
    }

    #[test]
    fn work_class_is_frame_max_across_operands_not_operand_zero() {
        // KISS-CLASSIFY §6.5-0010/§6.6-0013 FRAME-MAX ruling (Eric 2026-07-23,
        // KISS #82 finding 2 / PR #85): the work class is the per-axis max
        // extent across ALL operands, NOT operand-0's numel and NOT the output
        // frame. The two #85 disambiguating goldens pin frame-max against both
        // alternative readings.

        // Cell A — lhs[8,4096]·rhs[4096,8]→out[8,8]. frame-max =
        // max(8,4096)·max(4096,8) = 4096·4096 → grid; the OUTPUT frame (8·8=64)
        // would read block. Catches the output-frame reading.
        let a_lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let a_rhs = OperandDesc::new(2, &[4096, 8], &[8, 1], ElementKind::F32, 256);
        let a_out = OperandDesc::new(2, &[8, 8], &[8, 1], ElementKind::F32, 256);
        let ka = structure_key(OpCategory::Gemm, &[a_lhs, a_rhs, a_out], ArchSku::Sm89);
        assert_eq!(
            ka.work,
            WorkClass::GridStride,
            "frame-max (4096²) is grid, not the output-frame block reading"
        );

        // Cell B — lhs[8,8]·rhs[8,4096]→out[8,4096]. frame-max =
        // max(8,8,8)·max(8,4096,4096) = 8·4096 = 32768 → grid; OPERAND-0's numel
        // (8·8=64) would read block. Catches the operand-0-numel reading (the
        // bug this fix closes — under the old `work_class(operands.first())`
        // this derived block).
        let b_lhs = OperandDesc::new(2, &[8, 8], &[8, 1], ElementKind::F32, 256);
        let b_rhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let b_out = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let kb = structure_key(OpCategory::Gemm, &[b_lhs, b_rhs, b_out], ArchSku::Sm89);
        assert_eq!(
            kb.work,
            WorkClass::GridStride,
            "frame-max (8·4096) is grid, not the operand-0-numel block reading"
        );

        // Elementwise sanity: rank-aligned operands ⇒ frame-max ≡ operand-0
        // numel (the zero-churn case for every shipped elementwise golden).
        let e = OperandDesc::new(2, &[128, 256], &[256, 1], ElementKind::F32, 256);
        let ke = structure_key(OpCategory::BinaryElementwise, &[e, e, e], ArchSku::Sm89);
        assert_eq!(ke.work, WorkClass::GridStride);

        // A genuine size-1 operand-0 broadcast still reads the frame from the
        // larger operand: a[1,1] (numel 1, warp) with b[64,64] (4096, grid) ⇒
        // frame-max grid, never warp.
        let s = OperandDesc::new(2, &[1, 1], &[1, 1], ElementKind::F32, 256);
        let big = OperandDesc::new(2, &[64, 64], &[64, 1], ElementKind::F32, 256);
        let ks = structure_key(OpCategory::BinaryElementwise, &[s, big, big], ArchSku::Sm89);
        assert_eq!(
            ks.work,
            WorkClass::GridStride,
            "a small operand-0 must not shrink the frame below the larger operand"
        );
    }

    #[test]
    fn zero_length_inner_run_derives_scalar_vec_width_not_v4() {
        // §6.5-0009(c) E=0 divisibility trap (KISS #82/#87, cross-impl sweep
        // 2026-07-24): `inner_extent % L == 0` is VACUOUSLY TRUE at E==0, so a
        // ladder without a zero guard emits v4 for a zero-length run. Baracuda
        // is structurally immune — `inner_axis` selects ONLY a strictly-non-unit
        // axis (`shape[d] > 1`), so the divisibility ladder never sees E ∈ {0,1}.
        // This pins the OUTCOME (E=0 → Scalar/v1) so a future `inner_axis`
        // refactor that stopped excluding non-unit axes is caught. (KISS had the
        // bug + fixed it #87; Fuel had it + fixing; Baracuda never had it.)

        // A bare empty operand `[0]` / `[0,0]`: no axis is > 1, so inner_axis is
        // None → Scalar via the guard, and div bucket is Any — a consistent
        // (v1, da) pair, never the (v4, da) inconsistency the bug produces.
        for shape in [&[0i64][..], &[0, 0][..]] {
            let z = OperandDesc::new(
                shape.len(),
                shape,
                &vec![1i64; shape.len()],
                ElementKind::F32,
                256,
            );
            let k = structure_key(OpCategory::UnaryElementwise, &[z, z], ArchSku::Sm89);
            assert_eq!(
                k.operands[0].vec_width,
                VecWidth::Scalar,
                "empty operand {shape:?} must derive Scalar, never a vectorized width"
            );
            assert_eq!(k.operands[0].inner_div, DivBucket::Any);
        }

        // MIXED case `[4, 0]` (zero-length INNER axis): `inner_axis` skips axis 1
        // (0, not > 1) and picks axis 0 (4); a dense `[4,0]` has axis-0 stride 0,
        // so it lands Scalar before the divisibility loop. Pins the outcome
        // (a zero-inner operand → Scalar, never v4).
        let inner_zero = OperandDesc::new(2, &[4, 0], &[0, 1], ElementKind::F32, 256);
        let kz = structure_key(
            OpCategory::UnaryElementwise,
            &[inner_zero, inner_zero],
            ArchSku::Sm89,
        );
        assert_eq!(
            kz.operands[0].vec_width,
            VecWidth::Scalar,
            "[4,0] must derive Scalar"
        );

        // The load-bearing MECHANISM pin — `[0, 256]` (zero OUTER axis, non-zero
        // unit-stride inner): `inner_axis` SKIPS the zero axis 0 and picks axis 1
        // (256), so the divisibility ladder DOES run, on ext=256 (never the 0),
        // and correctly derives V4. This proves the vacuous-`E % L == 0`-at-0 path
        // is unreachable: a zero axis present in the operand does not corrupt the
        // ladder, because `inner_axis` fed it the real 256, not the 0.
        let outer_zero = OperandDesc::new(2, &[0, 256], &[256, 1], ElementKind::F32, 256);
        let ko = structure_key(
            OpCategory::UnaryElementwise,
            &[outer_zero, outer_zero],
            ArchSku::Sm89,
        );
        assert_eq!(
            ko.operands[0].vec_width,
            VecWidth::V4,
            "[0,256] must derive V4 from the real 256-inner — the zero axis is \
             skipped by inner_axis, never fed to the divisibility ladder"
        );
    }

    #[test]
    fn non_gemm_and_malformed_gemm_stay_none_and_byte_identical() {
        // A non-GEMM cell: no contraction facts, token has exactly 9 fields —
        // byte-identical to the pre-contraction codec.
        let a = OperandDesc::new(2, &[128, 256], &[256, 1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
        assert!(k.contraction.is_none());
        assert_eq!(k.to_token().split('|').count(), 9);
        // GEMM with a shape mismatch (K disagreement) → honest None.
        let bad = OperandDesc::new(2, &[100, 256], &[256, 1], ElementKind::F32, 256);
        let kb = structure_key(OpCategory::Gemm, &[a, bad, a], ArchSku::Sm89);
        assert!(kb.contraction.is_none());
        // GEMM with a transposed (column-major) operand → None (v1 is dense
        // row-major only).
        let t = OperandDesc::new(2, &[256, 128], &[1, 256], ElementKind::F32, 256);
        let kt = structure_key(OpCategory::Gemm, &[a, t, a], ArchSku::Sm89);
        assert!(kt.contraction.is_none());
    }
}

fn parse_operand(field: &str) -> Option<OperandKey> {
    let f: Vec<&str> = field.split('/').collect();
    if f.len() != 6 && f.len() != 7 {
        return None;
    }
    // From `sk8` the sixth part is the operand's dtype (a reserved one is refused here, as everywhere).
    let dtype = reject_reserved(dtype_from_code(f[5])?)?;
    // §6.7-0004: a seventh part must be `dl` or `dc`.
    let dequant = match f.get(6) {
        None => None,
        Some(&"dl") => Some(DequantForm::Linear),
        Some(&"dc") => Some(DequantForm::Codebook),
        Some(_) => return None,
    };
    let contig = match f[0] {
        "co" => Contiguity::Contig,
        "ic" => Contiguity::InnerContig,
        "st" => Contiguity::Strided,
        "br" => Contiguity::Broadcast,
        _ => return None,
    };
    let bcast = AxisMask(u8::from_str_radix(f[1], 16).ok()?);
    let vec_width = match f[2] {
        "v1" => VecWidth::Scalar,
        "v2" => VecWidth::V2,
        "v4" => VecWidth::V4,
        "v8" => VecWidth::V8,
        _ => return None,
    };
    let inner_div = match f[3] {
        "d16" => DivBucket::Div16,
        "d8" => DivBucket::Div8,
        "d4" => DivBucket::Div4,
        "d2" => DivBucket::Div2,
        "da" => DivBucket::Any,
        _ => return None,
    };
    let flipped = match f[4] {
        "f" => false,
        "r" => true,
        _ => return None,
    };
    Some(OperandKey {
        contig,
        bcast,
        vec_width,
        inner_div,
        flipped,
        dtype,
        dequant,
    })
}

/// The per-sub-key verdicts `parse_operand` collapses into `None`: a sub-key without its dtype, or with more parts than the
/// grammar has, is [`TokenDecline::BadOperandSubKey`]; a part after the dtype outside `{dl, dc}` is
/// [`TokenDecline::BadDequantForm`] (§6.7-0004); a dtype spelling outside the closed vocabulary is
/// [`TokenDecline::UnknownDtype`]; and the first sub-key's dtype must equal the cell's primary dtype, else
/// [`TokenDecline::PrimaryDtypeMismatch`] (a reserved dtype keeps its own verdict, found earlier).
fn check_subkeys(field: &str, primary: ElementKind) -> Result<(), TokenDecline> {
    if field.is_empty() {
        return Ok(());
    }
    for (i, sub) in field.split(';').enumerate() {
        let f: Vec<&str> = sub.split('/').collect();
        match f.len() {
            6 => {}
            7 if matches!(f[6], "dl" | "dc") => {}
            7 => return Err(TokenDecline::BadDequantForm),
            _ => return Err(TokenDecline::BadOperandSubKey),
        }
        let dtype = dtype_from_code(f[5]).ok_or(TokenDecline::UnknownDtype)?;
        if i == 0 && dtype != primary {
            return Err(TokenDecline::PrimaryDtypeMismatch);
        }
    }
    Ok(())
}

/// The dtypes the sub-keys of operand field `field` carry (those that parse).
fn carried_dtypes(field: &str) -> Vec<ElementKind> {
    field
        .split(';')
        .filter_map(|sub| sub.split('/').nth(5).and_then(dtype_from_code))
        .collect()
}

const fn idx_code(v: IdxWidth) -> &'static str {
    match v {
        // `ix32`/`ix64` per KISS-CLASSIFY-6.7-0003 — deliberately DISTINCT from
        // the `i32`/`i64` dtype tokens so the index-width field never aliases a
        // dtype spelling.
        IdxWidth::Idx32 => "ix32",
        IdxWidth::Idx64 => "ix64",
    }
}

const fn work_code(v: WorkClass) -> &'static str {
    match v {
        WorkClass::OneWarp => "warp",
        WorkClass::OneBlock => "block",
        WorkClass::GridStride => "grid",
    }
}

const fn contig_code(v: Contiguity) -> &'static str {
    match v {
        Contiguity::Contig => "co",
        Contiguity::InnerContig => "ic",
        Contiguity::Strided => "st",
        Contiguity::Broadcast => "br",
    }
}

const fn vec_code(v: VecWidth) -> &'static str {
    match v {
        VecWidth::Scalar => "v1",
        VecWidth::V2 => "v2",
        VecWidth::V4 => "v4",
        VecWidth::V8 => "v8",
    }
}

const fn div_code(v: DivBucket) -> &'static str {
    match v {
        DivBucket::Div16 => "d16",
        DivBucket::Div8 => "d8",
        DivBucket::Div4 => "d4",
        DivBucket::Div2 => "d2",
        DivBucket::Any => "da",
    }
}

/// The KISS-Classify closed-set dtype token spelling (§6.1). Public because the
/// KISS-Contract §6.8 `accumulation_type` field MUST use the SAME spelling as
/// the key's `<acc>` coordinate (one dtype, two surfaces — the sk3 RFC §4.2
/// pin), so the contract emitter spells through this one function.
#[must_use]
pub const fn dtype_token(v: ElementKind) -> &'static str {
    dtype_code(v)
}

const fn dtype_code(v: ElementKind) -> &'static str {
    use ElementKind::{
        B1, Bf16, Bool, Complex64, Complex128, F4E2M1, F6E2M3, F6E3M2, F8E3M4, F8E6M2, F8E8M0,
        F8UE4M3, F8UE5M3, F16, F32, F32Strict, F64, F128, Fp8E4M3B15, Fp8E4M3FN, Fp8E4M3FNUZ,
        Fp8E5M2, Fp8E5M2FNUZ, I2, I4, I8, I16, I32, I64, I128, I256, S1Z4M11, U2, U4, U8, U16, U32,
        U64, U128, U256,
    };
    match v {
        F16 => "f16",
        Bf16 => "bf16",
        F32 => "f32",
        // sk3 D4: the `f32s` spelling is RETIRED from the closed set
        // (§6.1-0005 forbids a strict-precision dtype token). Derived keys
        // never carry `F32Strict` (`canonical_dtype` folds it), so this arm is
        // the total-match backstop for a hand-built key: it spells the
        // canonical `f32`, and the strict axis rides the gem `<mp>` coordinate.
        F32Strict => "f32",
        F64 => "f64",
        I8 => "i8",
        U8 => "u8",
        I32 => "i32",
        I64 => "i64",
        // U32: index dtype. New code, so no pre-existing token changes (no
        // pre-existing cell keys a u32 operand) — STRUCTURE_KEY_VERSION stays 1.
        U32 => "u32",
        Bool => "bool",
        // sk3 D4: variant-explicit FP8. `e4m3fn` (OCP, SATFINITE, no-inf, max
        // 448) renames the bare `e4m3`; `e5m2` is ALREADY the variant-explicit
        // IEEE-style spelling (inf/NaN, max 57344) and stays.
        Fp8E4M3FN => "f8e4m3fn",
        Fp8E5M2 => "f8e5m2",
        // The AMD `fnuz` variants are RESERVED by §6.1-0001: part of the closed
        // vocabulary, no computation semantics at this schema version. They
        // spell so a reader can RECOGNIZE them and tell them apart from an
        // unknown token — the clause requires exactly that distinction. Using
        // one in a dtype position is a typed decline, not a parse failure.
        Fp8E4M3FNUZ => "f8e4m3fnuz",
        // MX shared block SCALES — active at sk4, not reserved.
        F8E8M0 => "f8e8m0",
        F8E6M2 => "f8e6m2",
        Fp8E5M2FNUZ => "f8e5m2fnuz",
        // RESERVED (KISS-CLASSIFY §6.1-0021): spelled so a reader recognizes it.
        Fp8E4M3B15 => "f8e4m3b15",
        I16 => "i16",
        U16 => "u16",
        U64 => "u64",
        // OCP MX elements (KISS-CLASSIFY §6.1-0014), usable, not reserved.
        F4E2M1 => "f4e2m1",
        F6E2M3 => "f6e2m3",
        F6E3M2 => "f6e3m2",
        // Union batch 1 (KISS 0.24.0, §6.1-0017 to -0020), appended after f6e3m2.
        F128 => "f128",
        I128 => "i128",
        U128 => "u128",
        I256 => "i256",
        U256 => "u256",
        F8E3M4 => "f8e3m4",
        F8UE4M3 => "f8ue4m3",
        F8UE5M3 => "f8ue5m3",
        I2 => "i2",
        S1Z4M11 => "s1z4m11",
        U2 => "u2",
        I4 => "i4",
        U4 => "u4",
        B1 => "b1",
        Complex64 => "c64",
        Complex128 => "c128",
    }
}

/// Parse the `sk<N>` version field under the canonical-form rule.
///
/// `Ok(v)` for a canonical decimal (`0` or `[1-9][0-9]*`); `Err(())` for anything
/// malformed.
///
/// **The canonical check runs before the numeric parse, and that ordering is the
/// whole point** (KISS-CLASSIFY-6.7-0015). A bare `parse::<u16>()` accepts both
/// `sk04` and `sk+4` as `4` — Rust's integer parser tolerates leading zeros and a
/// leading sign. Both spellings were accepted by this codec before this guard,
/// which is a wall that was not there.
fn parse_canonical_version(field: &str) -> Result<u16, ()> {
    let digits = field.strip_prefix("sk").ok_or(())?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    // Canonical: "0", or no leading zero.
    if digits.len() > 1 && digits.starts_with('0') {
        return Err(());
    }
    digits.parse::<u16>().map_err(|_| ())
}

/// `None` for a dtype that is RESERVED at this schema version, else the dtype.
///
/// The gate for "recognized but not usable" (KISS-Classify §6.1-0001). Separate
/// from [`dtype_from_code`] on purpose: recognizing a spelling and honouring a
/// key that uses it are different obligations, and the clause requires the first
/// while forbidding the second.
fn reject_reserved(dt: ElementKind) -> Option<ElementKind> {
    if dt.is_reserved() { None } else { Some(dt) }
}

/// The gate for an MX element in an accumulator position (KISS-Classify §6.1-0016):
/// the strict decode's counterpart of [`TokenDecline::ElementDtypeAsAccumulator`].
fn reject_mx_element(dt: ElementKind) -> Option<ElementKind> {
    if dt.is_mx_element() { None } else { Some(dt) }
}

/// The all-axes mask for a `rank`-dimensional iteration frame.
///
/// Truncating to `u8` mirrors [`AxisMask`]'s width exactly, so the encoder and
/// the decoder agree on the saturating case at `rank >= 8` instead of disagreeing
/// about a token neither can represent.
const fn all_axes_mask(rank: u8) -> u8 {
    ((1u16 << rank) - 1) as u8
}

/// Spell field 8, the reduce spec — KISS-CLASSIFY-6.6-0009 / §6.7-0005.
///
/// Four **distinctly-encoded** values, and the clause forbids overloading one
/// sentinel across two of them: `-` (not a reduction), `rall` (every
/// iteration-frame axis), `rlast` (exactly the lone innermost axis), and
/// `x<hh>` (any other reduced set).
///
/// # This is a producer MUST, and it was previously violated
///
/// This codec used to emit `x<hh>` for *every* non-empty mask, including the two
/// cases §6.7-0005 requires be spelled `rall`/`rlast` — "byte-different but
/// semantically identical", as the decoder's comment put it. Semantically
/// identical is not the standard the reduce field is held to: §6.6-0009 says the
/// `x<hh>` form MUST NOT be used for those two cases, precisely so that two
/// conforming implementations produce the same bytes for the same cell. A
/// reduction cell keyed by this crate and the same cell keyed by KISS would have
/// differed on every all-axes and every trailing-axis reduction.
///
/// # The rank-1 tie-break
///
/// A rank-1 reduction reduces a set that is *simultaneously* all axes and the
/// lone innermost axis. §6.6-0009 pins `rall` as the winner — checked first
/// here — "so two conforming implementations never disagree on the rank-1
/// encoding". Ordering these two branches the other way is a silent byte
/// divergence on the single most common reduction shape there is.
fn reduce_field_code(axes: AxisMask, rank: u8) -> String {
    if axes.is_empty() {
        return "-".to_string();
    }
    if rank > 0 {
        // `rall` BEFORE `rlast` — the §6.6-0009 precedence, load-bearing at rank 1.
        if axes.0 == all_axes_mask(rank) {
            return "rall".to_string();
        }
        if axes.0 == 1u8 << (rank - 1) {
            return "rlast".to_string();
        }
    }
    format!("x{:02x}", axes.0)
}

/// Decode field 8, the reduce spec — the reader half of [`reduce_field_code`].
///
/// The four §6.6-0009 encodings, and **only** the four. The sentinels resolve
/// against the token's `rank`: the widest-operand / input-axis space the mask
/// indexes (see [`structure_key`], `rank` = max operand rank).
///
/// # Rejecting a non-canonical spelling is required of the READER
///
/// §6.6-0009's fourth value is domain-restricted — it is an explicit bitmask
/// "for any reduced-axis set that is **neither all-axes nor the lone trailing
/// axis**". An `x03` at rank 2, whose bits are all axes, is therefore not an
/// instance of that value; it is outside all four, and §6.7-0005 says a reader
/// "MUST reject any other field-8 spelling with a typed decline". The clause's
/// prohibition on overloading one sentinel across two values binds the reader
/// that accepts such a token, not only the producer that emits it.
///
/// This codec accepted them until now, on the reasoning that declining was a
/// stronger claim than the clause made. It isn't, and the cost of the lenient
/// reading is concrete: normalizing on read makes `from_token` → `to_token`
/// byte-unstable, and **a key admitting two spellings for one meaning is not an
/// identity** — which is the entire basis for using a `structure_key` as a cache
/// key. §6.7-0008's round-trip byte-identity is scoped to keys whose fields
/// satisfy the §6.5–§6.6 domains, which these do not. (KISS architect ruling,
/// KISS #160.)
///
/// `x00` is rejected on the same footing: the empty set is `-`, and spelling it
/// as a bitmask is the same overload pointing at the first value instead of the
/// second or third.
///
/// # Errors
///
/// [`TokenDecline::NonCanonicalReduceField`] for a well-formed spelling of a set
/// that has a different canonical encoding; [`TokenDecline::Unrecognized`] for a
/// field that is not one of the four forms at all (including `rlast` in a rank-0
/// space, which has no trailing axis, and `rall` there, which would name the
/// empty set that `-` already owns).
fn parse_reduce_field(field: &str, rank: u8) -> Result<AxisMask, TokenDecline> {
    match field {
        "-" => Ok(AxisMask::EMPTY),
        "rall" if rank > 0 => Ok(AxisMask(all_axes_mask(rank))),
        "rlast" if rank > 0 => Ok(AxisMask(1u8 << (rank - 1))),
        // Rank 0 splits the two sentinels on §6.6-0009's real-set-vs-cannot-exist
        // axis, and they land on DIFFERENT codes.
        //
        // `rall` at rank 0 denotes a set that genuinely exists — all of zero axes
        // is the empty set — but whose canonical spelling is `-`. That is a
        // non-canonical spelling of a real set.
        //
        // `rlast` at rank 0 denotes no set at all: there is no trailing axis to
        // name. That is malformed, not merely mis-spelled.
        //
        // Both returned `Unrecognized` until KISS's decline corpus grew the two
        // rank-0 vectors and caught it. The comment that used to sit here had the
        // `rall` reasoning exactly right — "would denote the empty set, which is
        // `-`'s value" — and then returned the wrong code anyway, which is worth
        // noticing: prose agreeing with the spec does not make the code agree.
        "rall" => Err(TokenDecline::NonCanonicalReduceField),
        "rlast" => Err(TokenDecline::BadReduceField),
        s => {
            let hex = s.strip_prefix('x').ok_or(TokenDecline::Unrecognized)?;
            // §6.7-0005: `x` and exactly two lowercase hex digits. `from_str_radix` alone also takes
            // a sign, one digit, extra leading zeros and capitals, each a second spelling of a set.
            if hex.len() != 2 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(TokenDecline::Unrecognized);
            }
            let mask = u8::from_str_radix(hex, 16).map_err(|_| TokenDecline::Unrecognized)?;
            // Does the mask name an axis this cell HAS? `x04` is axis 2, which
            // does not exist at rank 2 — and this codec used to **accept** it,
            // producing a well-formed key over a nonexistent axis. That is the
            // worst shape of bug this leg can find: not a wrong decline code, but
            // a wrong ACCEPT, which under §6.8-0002's byte-exact matching serves
            // whatever kernel is filed under that token.
            //
            // Checked before the canonical test because out-of-range is the more
            // specific fact: a mask naming a missing axis is malformed regardless
            // of whether some sentinel would have spelled it.
            if mask & !all_axes_mask(rank) != 0 {
                return Err(TokenDecline::BadReduceField);
            }
            // Well-formed and in range, but is this set's canonical spelling one
            // of the sentinels (or `-`)? If so the token is outside all four
            // values.
            let canonical_is_elsewhere = mask == 0
                || (rank > 0 && (mask == all_axes_mask(rank) || mask == 1u8 << (rank - 1)));
            if canonical_is_elsewhere {
                return Err(TokenDecline::NonCanonicalReduceField);
            }
            Ok(AxisMask(mask))
        }
    }
}

/// The sk6 scale coordinate (§6.6-0022) is a dtype position like the others: removes a trailing `q<dtype>` from `comps` and
/// returns its dtype code.
fn take_scale_coordinate<'a>(comps: &mut Vec<&'a str>) -> Result<Option<&'a str>, TokenDecline> {
    let Some(s) = comps.last().and_then(|c| c.strip_prefix('q')) else {
        return Ok(None);
    };
    match dtype_from_code(s) {
        None => return Err(TokenDecline::UnknownDtype),
        Some(dt) if dt.is_reserved() => {
            return Err(TokenDecline::ReservedDtype {
                spelling: s.to_string(),
            });
        }
        Some(_) => {}
    }
    comps.pop();
    Ok(Some(s))
}

/// The four precision coordinates `<weight>/<acc>/<out>/<mp>`: three dtype codes that name no reserved dtype, a known `<mp>`, and
/// no MX element as the accumulator (§6.1-0016).
fn check_precision_codes(prec: &[&str]) -> Result<(), TokenDecline> {
    for code in &prec[..3] {
        match dtype_from_code(code) {
            None => return Err(TokenDecline::BadContractionField),
            Some(dt) if dt.is_reserved() => {
                return Err(TokenDecline::ReservedDtype {
                    spelling: (*code).to_string(),
                });
            }
            Some(_) => {}
        }
    }
    if mp_from_code(prec[3]).is_none() {
        return Err(TokenDecline::BadContractionField);
    }
    if dtype_from_code(prec[1]).is_some_and(ElementKind::is_mx_element) {
        return Err(TokenDecline::ElementDtypeAsAccumulator);
    }
    Ok(())
}

/// Report a *definitely* malformed `gem` contraction group.
///
/// A **sufficient** condition for badness, never a claim of goodness: everything
/// it rejects, [`StructureKey::from_token`]'s full contraction parse also
/// rejects, and a field that passes here may still fail there (geometry
/// components, size codes, layout orders) and fall through to the general
/// decline. That asymmetry is deliberate — the job is to *attribute* a failure
/// this codec has already decided on, not to become a second parser that could
/// disagree with the first.
///
/// Checks the trailing precision group `<wdt>/<acc>/<out>/<mp>`, which is
/// required on every gem cell (§6.7-0006) and is where the malformations that
/// are worth naming actually live.
///
/// # Errors
///
/// [`TokenDecline::ReservedDtype`] for a reserved dtype in any of the three
/// dtype slots — §6.1-0001 governs every dtype position, and these are dtype
/// positions; [`TokenDecline::BadContractionField`] for a malformed shape or an
/// unrecognized `<mp>` code.
fn attribute_bad_contraction(field: &str, operands: &str) -> Result<(), TokenDecline> {
    let Some(rest) = field.strip_prefix('c') else {
        return Err(TokenDecline::BadContractionField);
    };
    let mut comps: Vec<&str> = rest.split('/').collect();
    // The sk8 block length (§6.6-0022) is the LAST coordinate, `g16` or `g32`, and rides beside the scale only.
    let block = match comps.last().and_then(|c| c.strip_prefix('g')) {
        Some(n) => {
            comps.pop();
            Some(n)
        }
        None => None,
    };
    let has_scale = comps.last().is_some_and(|c| c.starts_with('q'));
    match (block, has_scale) {
        (Some("16" | "32"), true) | (None, false) => {}
        _ => return Err(TokenDecline::BadBlockLength),
    }
    let comps_scale = take_scale_coordinate(&mut comps)?;
    if comps.len() < 6 {
        return Err(TokenDecline::BadContractionField);
    }
    let prec = &comps[comps.len() - 4..];
    check_precision_codes(prec)?;
    // sk8: the weight, the output and the scale dtypes must each be one some operand sub-key carries.
    let carried = carried_dtypes(operands);
    let named = [dtype_from_code(prec[0]), dtype_from_code(prec[2])]
        .into_iter()
        .chain(comps_scale.map(dtype_from_code))
        .flatten();
    for dt in named {
        if !carried
            .iter()
            .any(|c| canonical_dtype(*c) == canonical_dtype(dt))
        {
            return Err(TokenDecline::OperandDtypeDisagrees);
        }
    }
    Ok(())
}

/// Decode the non-contraction `(acc + mp)` field (§6.7-0013) for a cell whose
/// compute dtype is `compute`.
///
/// The **single** implementation of this field's rules, deliberately: it is
/// called by [`StructureKey::from_token`] (which discards the reason) and by
/// [`StructureKey::parse_token`] (which reports it). Two copies would be two
/// opportunities for the strict path and the typed path to disagree about what
/// is legal, and a consumer would then get a decline reason describing a
/// different verdict than the one that was actually reached.
///
/// # Errors
///
/// - [`TokenDecline::BadAccMpField`] — not exactly two `/`-parts, or an
///   unrecognized `<mp>` code.
/// - [`TokenDecline::ReservedDtype`] — an accumulator that is a recognized but
///   reserved §6.1 member. Distinct from an unknown spelling, per §6.1-0001;
///   every dtype position is governed by that clause, and the accumulator slot
///   is a dtype position.
/// - [`TokenDecline::Unrecognized`] — an accumulator outside the closed set.
/// - [`TokenDecline::RedundantAccMpField`] — well-formed but all-default
///   (rule (d)).
fn parse_acc_mp(field: &str, compute: ElementKind) -> Result<AccMp, TokenDecline> {
    let parts: Vec<&str> = field.split('/').collect();
    // Exactly two. A contraction group (six parts) fails here, which is the
    // point: on a non-gem cell this slot is not the contraction group's.
    let [acc_code, mp_str] = parts[..] else {
        return Err(TokenDecline::BadAccMpField);
    };
    let acc = dtype_from_code(acc_code).ok_or(TokenDecline::Unrecognized)?;
    if acc.is_reserved() {
        return Err(TokenDecline::ReservedDtype {
            spelling: acc_code.to_string(),
        });
    }
    if acc.is_mx_element() {
        return Err(TokenDecline::ElementDtypeAsAccumulator);
    }
    let mp = mp_from_code(mp_str).ok_or(TokenDecline::BadAccMpField)?;
    // Rule (d). `AccMp::new` is the rule; asking it is how the encoder's notion
    // of "worth emitting" and the decoder's notion of "legal to have emitted"
    // stay the same notion.
    AccMp::new(compute, acc, mp).ok_or(TokenDecline::RedundantAccMpField)
}

fn dtype_from_code(s: &str) -> Option<ElementKind> {
    use ElementKind::{
        B1, Bf16, Bool, Complex64, Complex128, F4E2M1, F6E2M3, F6E3M2, F8E3M4, F8E6M2, F8E8M0,
        F8UE4M3, F8UE5M3, F16, F32, F64, F128, Fp8E4M3B15, Fp8E4M3FN, Fp8E4M3FNUZ, Fp8E5M2,
        Fp8E5M2FNUZ, I2, I4, I8, I16, I32, I64, I128, I256, S1Z4M11, U2, U4, U8, U16, U32, U64,
        U128, U256,
    };
    Some(match s {
        "f16" => F16,
        "bf16" => Bf16,
        "f32" => F32,
        // `"f32s"` deliberately ABSENT (sk3 D4 retirement) — a peer token still
        // spelling it is a typed decline. Likewise the bare `"e4m3"` (renamed
        // `e4m3fn`).
        //
        // The reserved `"e4m3fnuz"`/`"e5m2fnuz"` ARE recognized below. They were
        // absent before, which made them parse as UNKNOWN — the one thing
        // §6.1-0001 forbids, since it requires a reader to distinguish a
        // reserved member of the shared vocabulary from a token it has never
        // heard of. Recognizing is not accepting: they still decline at use.
        "f64" => F64,
        "i8" => I8,
        "i16" => I16,
        "u8" => U8,
        "u16" => U16,
        "u64" => U64,
        "f8e4m3fnuz" => Fp8E4M3FNUZ,
        "f8e8m0" => F8E8M0,
        "f8e6m2" => F8E6M2,
        "f8e5m2fnuz" => Fp8E5M2FNUZ,
        "f8e4m3b15" => Fp8E4M3B15,
        "f4e2m1" => F4E2M1,
        "f6e2m3" => F6E2M3,
        "f6e3m2" => F6E3M2,
        "f128" => F128,
        "i128" => I128,
        "u128" => U128,
        "i256" => I256,
        "u256" => U256,
        "f8e3m4" => F8E3M4,
        "f8ue4m3" => F8UE4M3,
        "f8ue5m3" => F8UE5M3,
        "i32" => I32,
        "i64" => I64,
        "u32" => U32,
        "bool" => Bool,
        "f8e4m3fn" => Fp8E4M3FN,
        "f8e5m2" => Fp8E5M2,
        "i2" => I2,
        "s1z4m11" => S1Z4M11,
        "u2" => U2,
        "i4" => I4,
        "u4" => U4,
        "b1" => B1,
        "c64" => Complex64,
        "c128" => Complex128,
        _ => return None,
    })
}

const fn mp_code(v: MpCode) -> &'static str {
    match v {
        // `st` (not `bs`): `<mp>` codes never begin with `b` — that prefix is
        // the batch coordinate's (sk3 RFC §4.1.2/§7).
        MpCode::St => "st",
        MpCode::Rm => "rm",
    }
}

fn mp_from_code(s: &str) -> Option<MpCode> {
    Some(match s {
        "st" => MpCode::St,
        "rm" => MpCode::Rm,
        // A future additive sub-code (`rm10`/`rm7`, §6.17) is an unknown
        // spelling here until adopted — typed decline, never a silent accept.
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ArchSku;

    /// Every [`TokenDecline`] maps to a **distinct** wire name.
    ///
    /// `wire_name`'s exhaustive match stops a *new* variant from silently
    /// inheriting a catch-all (proven: adding one is `error[E0004]` there). It
    /// cannot stop two variants from being given the *same* string, which fails
    /// in a nastier way — the build is green, the leg report is full, and two
    /// verdicts are quietly reported as one. A conformance run comparing
    /// verdicts would then agree with the reference for the wrong reason.
    ///
    /// The spellings are also pinned literally, because they are a contract with
    /// the KISS artifact rather than an implementation detail: a rename here
    /// compiles fine and misreports the leg.
    #[test]
    fn decline_wire_names_are_distinct_and_pinned() {
        let all = [
            TokenDecline::ReservedDtype {
                spelling: "f8e4m3fnuz".to_string(),
            },
            TokenDecline::Unrecognized,
            TokenDecline::UnsupportedSchemaVersion { version: 3 },
            TokenDecline::BadVersionPrefix,
            TokenDecline::BadAccMpField,
            TokenDecline::RedundantAccMpField,
            TokenDecline::NonCanonicalReduceField,
            TokenDecline::UnknownDtype,
            TokenDecline::UnknownCellClass,
            TokenDecline::BadOperandSubKey,
            TokenDecline::BadDequantForm,
            TokenDecline::ReduceNotGatedToRdc,
            TokenDecline::RdcWithoutReduce,
            TokenDecline::ContractionPresenceMismatch,
            TokenDecline::BadContractionField,
        ];
        let names: Vec<&str> = all.iter().map(TokenDecline::wire_name).collect();

        let mut sorted = names.clone();
        sorted.sort_unstable();
        let before = sorted.len();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            before,
            "two declines share a wire name — they would be reported as one: {names:?}"
        );

        assert_eq!(
            names,
            [
                "ReservedDtype",
                "Unrecognized",
                "UnsupportedSchemaVersion",
                "BadVersionPrefix",
                "BadAccMpField",
                "RedundantAccMpField",
                "NonCanonicalReduceField",
                "UnknownDtype",
                "UnknownCellClass",
                "BadOperandSubKey",
                "BadDequantForm",
                "ReduceNotGatedToRdc",
                "RdcWithoutReduce",
                "ContractionPresenceMismatch",
                "BadContractionField",
            ],
            "wire names are a contract with the KISS conformance artifact"
        );
    }

    /// Handed a redundant `(acc + mp)` internally, the encoder **omits** it
    /// rather than emitting a token its own decoder must reject (rule (d)).
    ///
    /// # Why this is a unit test
    ///
    /// `AccMp` is `#[non_exhaustive]`, so from outside this crate the only way in
    /// is `AccMp::new`, which refuses a non-deviating pair — the redundant value
    /// simply cannot be built, which is a stronger guarantee than any test. That
    /// leaves this defence reachable only in-crate, so it is tested in-crate.
    ///
    /// The alternative was to delete it as unreachable. It stays because
    /// `to_token` re-deriving through `AccMp::new` is what keeps the encoder's
    /// notion of "worth emitting" and the decoder's notion of "legal to have
    /// emitted" the *same* notion, and this crate builds `StructureKey` values by
    /// hand in dozens of places. Same lesson as the reserved-accumulator guard:
    /// an assertion written where the value cannot be constructed passes without
    /// exercising the code it names.
    #[test]
    fn redundant_acc_mp_is_omitted_not_emitted() {
        let g = "sk8|rdc|f32|cuda:sm89|ix32|warp|r2|co/00/v1/d8/f/f32;co/00/v1/da/f/f32|rall";
        let mut key = StructureKey::from_token(g).unwrap();

        // In-crate, the struct literal is permitted — so a redundant value can
        // exist here exactly as it can in this crate's own derivation code.
        key.acc_mp = Some(AccMp {
            acc: ElementKind::F32,
            mp: MpCode::St,
        });
        assert_eq!(
            key.to_token(),
            g,
            "the encoder must omit a redundant field, not emit an invalid token"
        );

        // Positive control: a deviating value on the same key does emit.
        key.acc_mp = Some(AccMp {
            acc: ElementKind::F64,
            mp: MpCode::St,
        });
        assert_eq!(key.to_token(), format!("{g}|f64/st"));
    }

    /// `parse_acc_mp` guards the accumulator slot against a RESERVED dtype on its
    /// own, independently of [`StructureKey::parse_token`]'s atom scan.
    ///
    /// # Why this test is a unit test and not an integration one
    ///
    /// It cannot be reached from either public entry point. `parse_token` scans
    /// every atom for a reserved spelling *before* it looks at the tenth field,
    /// so it answers first; `from_token` discards the reason entirely. A seeded
    /// mutation collapsing this branch into the unknown-token decline therefore
    /// survived the whole integration suite — the observable behaviour is
    /// identical, because the atom scan is what produces it.
    ///
    /// The branch stays because the two guards answer different questions: the
    /// atom scan is a coarse net over the whole token, this is the positional
    /// guard for one slot. Narrow the scan to dtype positions later — a
    /// reasonable thing to want — and this becomes the live enforcement of
    /// §6.1-0001 for the accumulator. Untested defence-in-depth is just untested
    /// code that looks reassuring, so it is tested here at the only level where
    /// it is observable.
    #[test]
    fn the_accumulator_slot_declines_a_reserved_dtype_on_its_own() {
        for spelling in ["f8e4m3fnuz", "f8e5m2fnuz"] {
            assert_eq!(
                parse_acc_mp(&format!("{spelling}/rm"), ElementKind::F32),
                Err(TokenDecline::ReservedDtype {
                    spelling: spelling.to_string()
                }),
                "a reserved accumulator must be recognized-and-declined, never unknown"
            );
        }
        // Distinctness is the clause's actual requirement (§6.1-0001), so pin the
        // other verdict too: an unknown spelling must NOT report as reserved.
        assert_eq!(
            parse_acc_mp("f99/rm", ElementKind::F32),
            Err(TokenDecline::Unrecognized)
        );
        // Positive control — every assertion above is a refusal.
        assert_eq!(
            parse_acc_mp("f64/rm", ElementKind::F32),
            Ok(AccMp {
                acc: ElementKind::F64,
                mp: MpCode::Rm
            })
        );
    }

    /// spec/namespaces/cuda.md §4 — BACKS the "a `cuda:` capability-set is a
    /// single scalar, no variable-length list" claim (which makes the §6.8-0007
    /// digest structurally unreachable) with a test rather than prose: every
    /// token this crate emits for a CUDA SKU is a single scalar.
    ///
    /// # What this test STOPPED checking when the target model opened, and why
    ///
    /// It used to also assert `arch_from_code("cuda:sm80+sm90a").is_none()` —
    /// that a list-shaped `cuda:` token does not parse. It no longer can, and
    /// that is correct rather than a regression.
    ///
    /// `TargetId::parse` enforces the KISS §6.8 **grammar** (§6.8-0001 shape,
    /// §6.8-0005 charset) and nothing else, because §6.8-0004 puts each
    /// namespace's capability-set vocabulary in **its maintainer's** hands. `+`
    /// is not a byte §6.8-0005 forbids, so `cuda:sm80+sm90a` is a well-formed
    /// token about which this crate has no opinion. Rejecting it here would be
    /// this crate legislating the `cuda:` vocabulary — exactly the coupling the
    /// open target model exists to remove.
    ///
    /// So the annex claim is still backed for what this crate **produces**, and
    /// enforcement for what it **consumes** now belongs to the namespace owner.
    /// That is a real narrowing of scope and it is recorded here rather than
    /// deleted, because a future reader will otherwise find the annex asserting
    /// something no test covers and assume the test was lost.
    #[test]
    fn the_cuda_tokens_this_crate_emits_are_single_scalars() {
        for v in [ArchSku::Sm80, ArchSku::Sm89, ArchSku::Sm90, ArchSku::Sm90a] {
            let t = TargetId::from(v).as_str();
            let body = t
                .strip_prefix("cuda:sm")
                .unwrap_or_else(|| panic!("token {t} must start with `cuda:sm`"));
            let digits = body.strip_suffix('a').unwrap_or(body);
            assert!(
                !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
                "token {t}: sm-number must be non-empty ASCII digits, got {digits:?}"
            );
            assert!(
                !t.bytes()
                    .any(|b| matches!(b, b'+' | b',' | b'|' | b' ' | b'-')),
                "token {t} carries a list/range separator; cuda: sets are single scalars (annex §4)"
            );
        }
    }

    fn od(shape: &[i64], strides: &[i64], dtype: ElementKind, align: u32) -> OperandDesc {
        OperandDesc::new(shape.len(), shape, strides, dtype, align)
    }

    #[test]
    fn contiguous_f32_vectorizes_to_v4() {
        // [128, 256] row-major f32, 256-byte aligned: inner extent 256 (%16),
        // f32 caps at V4 (float4 = 16 bytes).
        let a = od(&[128, 256], &[256, 1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
        assert_eq!(k.n_operands, 3);
        assert_eq!(k.operands[0].contig, Contiguity::Contig);
        assert_eq!(k.operands[0].vec_width, VecWidth::V4);
        assert_eq!(k.operands[0].inner_div, DivBucket::Div16);
        assert_eq!(k.idx, IdxWidth::Idx32);
        assert_eq!(k.work, WorkClass::GridStride);
        assert_eq!(k.rank, 2); // raw iteration rank (collapse is deferred)
        assert!(!k.operands[0].flipped);
    }

    #[test]
    fn f16_contiguous_vectorizes_to_v8() {
        let a = od(&[64, 128], &[128, 1], ElementKind::F16, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89);
        assert_eq!(k.operands[0].vec_width, VecWidth::V8); // f16 V8 = 16 bytes
    }

    #[test]
    fn broadcast_axis_detected() {
        // Second operand broadcasts axis 0 (stride 0 over extent 128).
        let a = od(&[128, 256], &[256, 1], ElementKind::F32, 256);
        let b = od(&[128, 256], &[0, 1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::BinaryElementwise, &[a, b, a], ArchSku::Sm89);
        assert_eq!(k.operands[1].contig, Contiguity::Broadcast);
        assert!(k.operands[1].bcast.is_set(0));
        assert!(!k.operands[1].bcast.is_set(1));
    }

    #[test]
    fn negative_stride_is_flipped() {
        // Reversed innermost axis.
        let a = od(&[128, 256], &[256, -1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89);
        assert!(k.operands[0].flipped);
        assert_eq!(k.operands[0].vec_width, VecWidth::Scalar); // reversed ⇒ no vec in v1
    }

    #[test]
    fn transposed_view_is_strided() {
        // [128, 256] transposed: strides [1, 128] — inner axis stride 128 ≠ 1.
        let a = od(&[128, 256], &[1, 128], ElementKind::F32, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89);
        assert_eq!(k.operands[0].contig, Contiguity::Strided);
        assert_eq!(k.operands[0].vec_width, VecWidth::Scalar);
    }

    #[test]
    fn large_tensor_needs_idx64() {
        // 2^31 elements ⇒ max offset ≥ 2^31.
        let big: i64 = 1 << 16;
        let a = od(&[big, big], &[big, 1], ElementKind::F16, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm90a);
        assert_eq!(k.idx, IdxWidth::Idx64);
    }

    #[test]
    fn token_round_trips() {
        let a = od(&[128, 256], &[256, 1], ElementKind::F32, 256);
        let b = od(&[128, 256], &[0, 1], ElementKind::F32, 256);
        let c = od(&[128, 256], &[256, -1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::BinaryElementwise, &[a, b, c], ArchSku::Sm89);
        let token = k.to_token();
        let parsed = StructureKey::from_token(&token).expect("round-trip parse");
        assert_eq!(k, parsed);
        // Token is human-greppable.
        assert!(token.starts_with("sk8|ew2|f32|cuda:sm89|"));
    }

    #[test]
    fn from_token_rejects_more_than_max_operands() {
        // A token carrying MORE than MAX_OPERANDS operand fields MUST be a typed
        // decline (None), never a silent truncation to the first MAX_OPERANDS —
        // otherwise two distinct operand lists collapse to the same parsed key,
        // violating the KISS-Classify closed-membership / never-silently-accept
        // discipline (an untrusted peer supplies these tokens over the wire).
        let op = "co/00/v4/d16/f/f32";
        let too_many = std::iter::repeat_n(op, MAX_OPERANDS + 1)
            .collect::<Vec<_>>()
            .join(";");
        let token = format!("sk8|ew2|f32|cuda:sm89|ix32|grid|r2|{too_many}|-");
        assert_eq!(
            StructureKey::from_token(&token),
            None,
            "an over-MAX_OPERANDS token must be rejected, not truncated"
        );
    }

    #[test]
    fn from_token_rejects_rank_above_max() {
        // The rank field is bounded by MAX_RANK; a token claiming a larger rank is
        // malformed and MUST be a typed decline, not silently accepted (downstream
        // consumers index MAX_RANK-sized arrays with it).
        let token = format!(
            "sk8|ew2|f32|cuda:sm89|ix32|grid|r{}|co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-",
            MAX_RANK + 1
        );
        assert_eq!(
            StructureKey::from_token(&token),
            None,
            "a rank above MAX_RANK must be rejected"
        );
    }

    #[test]
    fn try_new_rejects_rank_above_max() {
        let big = [1i64; MAX_RANK + 1];
        assert_eq!(
            OperandDesc::try_new(MAX_RANK + 1, &big, &big, ElementKind::F32, 256),
            None,
            "try_new must decline rank > MAX_RANK, not panic"
        );
    }

    #[test]
    fn try_new_rejects_slices_shorter_than_rank() {
        // rank claims 3 axes but only 2 extents/strides are supplied.
        assert_eq!(
            OperandDesc::try_new(3, &[8, 8], &[8, 1], ElementKind::F32, 256),
            None,
            "try_new must decline shape/strides shorter than rank, not panic"
        );
    }

    #[test]
    fn try_new_accepts_a_valid_operand() {
        let d = OperandDesc::try_new(2, &[8, 4], &[4, 1], ElementKind::F32, 256)
            .expect("a well-formed operand must construct");
        assert_eq!(d.rank, 2);
        assert_eq!(&d.shape[..2], &[8, 4]);
        assert_eq!(&d.strides[..2], &[4, 1]);
        assert_eq!(d.dtype, ElementKind::F32);
    }

    #[test]
    fn u32_variant_is_additive_preexisting_token_byte_identical() {
        // The ElementKind::U32 addition (Model-A gather/scatter contract wiring)
        // is codec-additive: the token codec is spelling-keyed, not
        // discriminant-keyed, so adding a dtype shifts no existing dtype's code.
        // (The schema version moves for UNRELATED reasons — sk3's gem precision
        // coordinates, then sk4's respell + `(acc+mp)`; the U32 addition itself
        // required no bump.) Pin the canonical f32 token verbatim so a future
        // reshuffle that perturbs it is caught.
        assert_eq!(
            STRUCTURE_KEY_VERSION, 8,
            "codec sits at the KISS-aligned schema version 8 (sk8 schema event)"
        );
        let a = od(&[128, 256], &[256, 1], ElementKind::F32, 256);
        let k = structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
        assert_eq!(
            k.to_token(),
            "sk8|ew2|f32|cuda:sm89|ix32|grid|r2|co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32|-",
            "the canonical f32 cell serializes to the KISS-aligned sk3 token"
        );
    }

    #[test]
    fn u32_dtype_round_trips_through_the_codec() {
        // The u32 dtype codec (dtype_code / dtype_from_code) round-trips both
        // directly AND through a full token (a top-level-u32 key — operand 0's
        // dtype is the token's dtype field; the per-operand index dtype rides the
        // OP, not the key, so it is intentionally NOT a per-operand token field).
        assert_eq!(dtype_code(ElementKind::U32), "u32");
        assert_eq!(dtype_from_code("u32"), Some(ElementKind::U32));
        let a = od(&[128, 64], &[64, 1], ElementKind::U32, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89);
        assert_eq!(k.dtype, ElementKind::U32);
        assert_eq!(
            k.operands[0].vec_width,
            VecWidth::V4,
            "u32 is a 4-byte dtype"
        );
        let token = k.to_token();
        assert!(
            token.starts_with("sk8|ew1|u32|"),
            "the token spells u32: {token}"
        );
        let parsed = StructureKey::from_token(&token).expect("u32 token round-trips");
        assert_eq!(k, parsed, "a u32 key round-trips byte-identically");
    }

    #[test]
    fn reduction_reduce_axes_derived_from_keepdim_form() {
        let x = od(&[4, 8], &[8, 1], ElementKind::F32, 256);
        // Keepdim reduce of the LAST axis: [4,8] -> [4,1] sets bit 1.
        let out_last = od(&[4, 1], &[1, 1], ElementKind::F32, 256);
        let k_last = structure_key(OpCategory::Reduction, &[x, out_last], ArchSku::Sm89);
        assert_eq!(k_last.reduce_axes, AxisMask(0b10));
        // Keepdim reduce of AXIS 0: [4,8] -> [1,8] sets bit 0 — a DIFFERENT cell.
        let out_ax0 = od(&[1, 8], &[8, 1], ElementKind::F32, 256);
        let k_ax0 = structure_key(OpCategory::Reduction, &[x, out_ax0], ArchSku::Sm89);
        assert_eq!(k_ax0.reduce_axes, AxisMask(0b01));
        assert_ne!(k_last.to_token(), k_ax0.to_token()); // honest miss: axis-0 != last
        // Collapsed (rank-reduced) output is un-inferable ⇒ empty (undetermined).
        let out_collapse = od(&[4], &[1], ElementKind::F32, 256);
        let k_col = structure_key(OpCategory::Reduction, &[x, out_collapse], ArchSku::Sm89);
        assert_eq!(k_col.reduce_axes, AxisMask::EMPTY);
        // Non-reduction op stays empty even with a size-1 axis present.
        let k_ew = structure_key(
            OpCategory::BinaryElementwise,
            &[out_last, out_last, out_last],
            ArchSku::Sm89,
        );
        assert_eq!(k_ew.reduce_axes, AxisMask::EMPTY);
        // A non-empty reduce_axes round-trips through the token.
        let parsed = StructureKey::from_token(&k_ax0.to_token()).expect("round-trip");
        assert_eq!(k_ax0, parsed);
    }

    /// Field 8 admits **exactly one** spelling per reduced-axis set.
    ///
    /// This test previously asserted the opposite for the bitmask cases — that
    /// `x07` at rank 3 was accepted alongside `rall`, "semantically identical to
    /// the explicit mask Baracuda itself emits". That leniency is now a decline,
    /// per the KISS architect's ruling (KISS #160): §6.6-0009's `x<hh>` value is
    /// domain-restricted to sets that are *neither* all-axes *nor* the lone
    /// trailing axis, so `x07`-at-rank-3 is not an instance of it, and §6.7-0005
    /// requires a reader to reject any other field-8 spelling.
    ///
    /// The old assertion was not merely permissive, it was self-defeating: two
    /// accepted spellings for one set makes `from_token` → `to_token`
    /// byte-unstable, and a key with two spellings for one meaning is not an
    /// identity — which is the only reason to have a `structure_key` at all.
    #[test]
    fn field_8_admits_exactly_one_spelling_per_reduced_set() {
        let base = "sk8|rdc|f32|cuda:sm89|ix32|grid|r3|\
                    co/00/v4/d16/f/f32;co/00/v4/d16/f/f32;co/00/v4/d16/f/f32";

        // The two sentinels resolve against `rank`.
        let k_all = StructureKey::from_token(&format!("{base}|rall")).expect("rall accepted");
        assert_eq!(k_all.reduce_axes, AxisMask(0b111));
        let k_last = StructureKey::from_token(&format!("{base}|rlast")).expect("rlast accepted");
        assert_eq!(k_last.reduce_axes, AxisMask(0b100));

        // And their bitmask equivalents are now REFUSED, with a verdict that
        // says which of the four encodings was owed rather than "unknown token".
        for (field, set) in [("x07", "all axes"), ("x04", "the lone trailing axis")] {
            assert_eq!(
                StructureKey::parse_token(&format!("{base}|{field}")),
                Err(TokenDecline::NonCanonicalReduceField),
                "`{field}` at rank 3 spells {set}, whose canonical encoding is a sentinel"
            );
        }
        // `x00` is the same overload aimed at `-`.
        assert_eq!(
            StructureKey::parse_token(&format!("{base}|x00")),
            Err(TokenDecline::NonCanonicalReduceField)
        );

        // Positive control: a set with NO sentinel keeps the bitmask form, so
        // the assertions above are about canonicalization and not about `x<hh>`
        // having been refused wholesale.
        let k_mid = StructureKey::from_token(&format!("{base}|x03")).expect("x03 accepted");
        assert_eq!(k_mid.reduce_axes, AxisMask(0b011));
        assert_eq!(k_mid.to_token(), format!("{base}|x03"), "round-trip stable");

        // Neither sentinel has a referent in a rank-0 space: `rlast` has no
        // trailing axis, and `rall` would name the empty set that `-` owns.
        let r0 = "sk8|ew1|f32|cuda:sm89|ix32|grid|r0|co/00/v1/d16/f/f32;co/00/v1/d16/f/f32";
        assert_eq!(StructureKey::from_token(&format!("{r0}|rlast")), None);
        assert_eq!(StructureKey::from_token(&format!("{r0}|rall")), None);
        assert!(
            StructureKey::from_token(&format!("{r0}|-")).is_some(),
            "control: a rank-0 cell is spelled `-`"
        );
    }

    #[test]
    fn scalar_operand_is_contiguous() {
        let s = od(&[], &[], ElementKind::F32, 256);
        let k = structure_key(OpCategory::UnaryElementwise, &[s, s], ArchSku::Sm80);
        assert_eq!(k.rank, 0);
        assert_eq!(k.operands[0].contig, Contiguity::Contig);
        assert_eq!(k.work, WorkClass::OneWarp);
    }

    #[test]
    fn from_tensor_ref_projects_dtype_and_shape() {
        // Build a TensorRef-shaped desc through the adapter path is exercised in
        // integration tests with a real DeviceSlice; here we validate the plain
        // constructor parity the adapter relies on.
        let a = OperandDesc::new(2, &[8, 16], &[16, 1], ElementKind::Bf16, 256);
        assert_eq!(a.rank, 2);
        assert_eq!(a.dtype, ElementKind::Bf16);
        assert_eq!(a.shape[1], 16);
    }

    /// Tiny deterministic PRNG for fuzz coverage — no external dependency.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    #[test]
    fn from_token_never_panics_on_arbitrary_input() {
        // `from_token` parses tokens from an untrusted peer (telemetry / wire): it
        // must NEVER panic (no unbounded alloc, no index OOB, no parse crash) — only
        // `Some(key)` or `None`, whatever the bytes.
        fn junk(rng: &mut Lcg, n: usize) -> String {
            (0..n)
                .map(|_| char::from((rng.next() % 94 + 33) as u8))
                .collect()
        }
        let mut rng = Lcg(0x0000_F00D);

        // (1) Pure-random junk — exercises the outer split + field-count + magic
        // guards. (A random alphabet almost never lands the 9/10 pipes with an
        // in-range rank needed to reach the field parsers — hence stage (2).)
        let alpha = b"sk012|binuecmpgemredf32f64s8u8i32i64u32sm89sm80cuda:ix\
                      gridwarpblockr;co/icstbrvda-cxtsml0123456789";
        for _ in 0..4000 {
            let len = (rng.next() % 140) as usize;
            let s: String = (0..len)
                .map(|_| {
                    let pick = (rng.next() as usize) % (alpha.len() + 4);
                    char::from(if pick < alpha.len() {
                        alpha[pick]
                    } else {
                        (rng.next() % 128) as u8
                    })
                })
                .collect();
            let _ = StructureKey::from_token(&s);
        }

        // (2) STRUCTURAL mutation of VALID tokens — the only way to fuzz the DEEP
        // parsers (`op`/`dtype`/`arch`, per-operand `parse_operand`, the 10th
        // contraction sub-parser) past the 9/10-part + `rank ≤ MAX_RANK` guards.
        // Both bases are asserted to fully round-trip first, so from_token
        // provably reaches every field parser on them; the mutations then fuzz
        // around that reachable point.
        let a = OperandDesc::new(1, &[1 << 16], &[1], ElementKind::F32, 4);
        let ew = structure_key_token(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89);
        let lhs = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[4096, 4096], &[4096, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(2, &[8, 4096], &[4096, 1], ElementKind::F32, 256);
        let gemm = structure_key_token(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        assert!(
            StructureKey::from_token(&ew).is_some(),
            "base elementwise token must round-trip: {ew}"
        );
        assert!(
            StructureKey::from_token(&gemm).is_some(),
            "base gemm token must round-trip: {gemm}"
        );
        assert_eq!(
            gemm.split('|').count(),
            10,
            "gemm token must carry the 10th contraction field: {gemm}"
        );
        for _ in 0..8000 {
            let base = if rng.next() & 1 == 0 { &ew } else { &gemm };
            let mut parts: Vec<String> = base.split('|').map(String::from).collect();
            for _ in 0..(1 + rng.next() % 3) {
                if parts.is_empty() {
                    parts.push(junk(&mut rng, 3));
                    continue;
                }
                let i = (rng.next() as usize) % parts.len();
                match rng.next() % 8 {
                    0 => {
                        parts.remove(i);
                    }
                    1 => {
                        let f = parts[i].clone();
                        parts.insert(i, f);
                    }
                    2 => {
                        let n = (rng.next() % 12) as usize;
                        parts[i] = junk(&mut rng, n);
                    }
                    3 => {
                        let j = junk(&mut rng, 4);
                        parts[i].push_str(&j);
                    }
                    4 => parts[i] = format!("r{}", rng.next() % 100_000), // wild rank
                    5 => {
                        let l = parts[i].len();
                        if l > 0 {
                            parts[i].truncate((rng.next() as usize) % l);
                        }
                    }
                    6 => parts.insert(i, String::new()),
                    _ => {
                        let l = parts[i].len();
                        if l > 0 {
                            let k = (rng.next() as usize) % l;
                            let mut b = parts[i].clone().into_bytes();
                            b[k] = (rng.next() % 94 + 33) as u8;
                            parts[i] = String::from_utf8_lossy(&b).into_owned();
                        }
                    }
                }
            }
            let _ = StructureKey::from_token(&parts.join("|"));
        }

        // (3) Adversarial DoS-shaped + boundary inputs, plus targeted vectors that
        // reach the operand + contraction parsers with an IN-RANGE rank (r2), which
        // the over-MAX_RANK `r250` vector below never does.
        let _ = StructureKey::from_token("");
        let _ = StructureKey::from_token(&"|".repeat(10_000));
        let _ = StructureKey::from_token(&"a".repeat(200_000));
        // Over-MAX_RANK rank — declines at the rank guard (never reaches operands).
        let _ = StructureKey::from_token(&format!(
            "sk8|ew2|f32|cuda:sm89|ix32|grid|r250|{}|-",
            "co/00/v4/d16/f/f32;".repeat(50)
        ));
        // In-range rank + over-MAX_OPERANDS operand list — MUST reach parse_operand,
        // then decline gracefully.
        let _ = StructureKey::from_token(&format!(
            "sk8|ew2|f32|cuda:sm89|ix32|grid|r2|{}|-",
            "co/00/v1/d16/f/f32;".repeat(50)
        ));
        // A valid gemm base with only its 10th (contraction) field corrupted —
        // reaches the contraction sub-parser with everything else well-formed.
        let mut gp: Vec<String> = gemm.split('|').map(String::from).collect();
        gp[9] = "garbage/contraction/field".to_string();
        let _ = StructureKey::from_token(&gp.join("|"));
    }
}

#[cfg(test)]
mod contraction_mutation_pins {
    //! Pins found by the 2026-10-17 mutation audit of the contraction checks: each test
    //! kills a mutant the suite let survive, named in its comment.
    use super::*;
    use crate::{ArchSku, ElementKind, OpCategory};

    #[test]
    fn the_accumulator_lattice_is_f64_i32_f32() {
        // Deleting the `F64` arm or the integer arm falls through to `f32`.
        assert_eq!(contraction_acc(ElementKind::F64), ElementKind::F64);
        for dt in [
            ElementKind::I8,
            ElementKind::U8,
            ElementKind::I4,
            ElementKind::U4,
            ElementKind::I2,
            ElementKind::U2,
            ElementKind::B1,
        ] {
            assert_eq!(contraction_acc(dt), ElementKind::I32, "{dt:?}");
        }
        for dt in [ElementKind::F32, ElementKind::F16, ElementKind::Bf16] {
            assert_eq!(contraction_acc(dt), ElementKind::F32, "{dt:?}");
        }
    }

    #[test]
    fn the_legacy_bridge_keys_an_f64_gemm_at_an_f64_accumulator() {
        let lhs = OperandDesc::new(2, &[8, 16], &[16, 1], ElementKind::F64, 256);
        let rhs = OperandDesc::new(2, &[16, 4], &[4, 1], ElementKind::F64, 256);
        let out = OperandDesc::new(2, &[8, 4], &[4, 1], ElementKind::F64, 256);
        let key = structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89);
        let c = key.contraction.expect("a dense f64 gemm is a contraction");
        assert_eq!(c.acc, ElementKind::F64);
    }

    #[test]
    fn the_legacy_bridge_derives_no_contraction_from_five_operands() {
        // `||` -> `&&` on the arity gate: five operands is neither `[lhs, rhs, out]`
        // nor `[lhs, rhs, bias, out]`, and must not read the fifth as the output.
        let lhs = OperandDesc::new(2, &[8, 16], &[16, 1], ElementKind::F32, 256);
        let rhs = OperandDesc::new(2, &[16, 4], &[4, 1], ElementKind::F32, 256);
        let out = OperandDesc::new(2, &[8, 4], &[4, 1], ElementKind::F32, 256);
        let bias = OperandDesc::new(1, &[4], &[1], ElementKind::F32, 256);
        let key = structure_key(
            OpCategory::Gemm,
            &[lhs, rhs, bias, bias, out],
            ArchSku::Sm89,
        );
        assert!(key.contraction.is_none(), "five operands are no gemm shape");
    }

    fn od(shape: &[i64], strides: &[i64]) -> OperandDesc {
        OperandDesc::new(shape.len(), shape, strides, ElementKind::F32, 256)
    }

    fn gemm_has_contraction(lhs: OperandDesc, rhs: OperandDesc, out: OperandDesc) -> bool {
        structure_key(OpCategory::Gemm, &[lhs, rhs, out], ArchSku::Sm89)
            .contraction
            .is_some()
    }

    #[test]
    fn the_legacy_bridge_refuses_a_gemm_whose_operand_ranks_disagree() {
        // `||` -> `&&` on the rank-agreement gate: either of rhs/out alone differing.
        let (lhs, rhs, out) = (
            od(&[8, 16], &[16, 1]),
            od(&[16, 4], &[4, 1]),
            od(&[8, 4], &[4, 1]),
        );
        assert!(
            gemm_has_contraction(lhs, rhs, out),
            "control: agreeing ranks"
        );
        let rhs3 = od(&[16, 4, 1], &[4, 1, 1]);
        assert!(!gemm_has_contraction(lhs, rhs3, out), "rhs rank differs");
        let out3 = od(&[8, 4, 1], &[4, 1, 1]);
        assert!(!gemm_has_contraction(lhs, rhs, out3), "out rank differs");
    }

    #[test]
    fn the_legacy_bridge_refuses_a_rank_2_output_that_is_not_dense_row_major() {
        // `&&` -> `||` in `dense`: each stride wrong alone.
        let (lhs, rhs) = (od(&[8, 16], &[16, 1]), od(&[16, 4], &[4, 1]));
        assert!(
            gemm_has_contraction(lhs, rhs, od(&[8, 4], &[4, 1])),
            "control"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[8, 4], &[5, 1])),
            "row stride"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[8, 4], &[4, 2])),
            "column stride"
        );
    }

    #[test]
    fn the_legacy_bridge_refuses_a_rank_3_gemm_one_disagreement_at_a_time() {
        // Every term of the rank-3 refusal chain, failing alone while all the others
        // hold: the chain is `||`, so each alone must refuse (a `||` -> `&&` mutant
        // needs two to fail at once).
        let lhs = od(&[2, 8, 16], &[128, 16, 1]);
        let rhs = od(&[2, 16, 4], &[64, 4, 1]);
        let out = od(&[2, 8, 4], &[32, 4, 1]);
        assert!(
            gemm_has_contraction(lhs, rhs, out),
            "control: all terms hold"
        );
        assert!(
            !gemm_has_contraction(lhs, od(&[3, 16, 4], &[64, 4, 1]), out),
            "batch of lhs != batch of rhs"
        );
        assert!(
            !gemm_has_contraction(lhs, od(&[2, 15, 4], &[60, 4, 1]), out),
            "K of lhs != K of rhs"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[3, 8, 4], &[32, 4, 1])),
            "out batch != batch"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[2, 7, 4], &[28, 4, 1])),
            "out M != M"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[2, 8, 5], &[40, 5, 1])),
            "out N != N"
        );
    }

    #[test]
    fn the_legacy_bridge_refuses_a_fused_bias_that_is_not_a_dense_column_vector() {
        // `||` -> `&&` in the bias check: each of rank, extent and stride wrong alone.
        let (lhs, rhs, out) = (
            od(&[8, 16], &[16, 1]),
            od(&[16, 4], &[4, 1]),
            od(&[8, 4], &[4, 1]),
        );
        let with_bias = |bias| {
            structure_key(OpCategory::Gemm, &[lhs, rhs, bias, out], ArchSku::Sm89).contraction
        };
        assert!(
            with_bias(od(&[4], &[1])).is_some(),
            "control: dense [N] bias"
        );
        assert!(with_bias(od(&[4, 1], &[1, 1])).is_none(), "rank 2");
        assert!(with_bias(od(&[5], &[1])).is_none(), "extent != N");
        assert!(with_bias(od(&[4], &[2])).is_none(), "strided");
    }

    #[test]
    fn the_legacy_bridge_refuses_a_rank_3_output_that_is_not_dense_row_major() {
        // `&&` -> `||` in `dense3`, and `!dense3` as the last term: each stride alone.
        let lhs = od(&[2, 8, 16], &[128, 16, 1]);
        let rhs = od(&[2, 16, 4], &[64, 4, 1]);
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[2, 8, 4], &[31, 4, 1])),
            "batch stride"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[2, 8, 4], &[32, 5, 1])),
            "row stride"
        );
        assert!(
            !gemm_has_contraction(lhs, rhs, od(&[2, 8, 4], &[32, 4, 2])),
            "column stride"
        );
    }
}

#[cfg(test)]
mod codec_and_helper_pins {
    //! Pins found by the 2026-10-17 mutation audit of this whole file: each test kills
    //! a mutant the suite let survive, named in its comment.
    use super::*;
    use crate::{ArchSku, ElementKind, OpCategory};

    fn od(shape: &[i64], strides: &[i64]) -> OperandDesc {
        OperandDesc::new(shape.len(), shape, strides, ElementKind::F32, 256)
    }

    #[test]
    fn every_dtype_spelling_round_trips_through_the_codec() {
        // Deleting any `dtype_from_code` arm turns a spelled dtype into "unknown".
        use ElementKind::*;
        for dt in [
            F16,
            Bf16,
            F32,
            F64,
            I8,
            I16,
            I32,
            I64,
            U8,
            U16,
            U32,
            U64,
            Bool,
            I4,
            U4,
            I2,
            U2,
            B1,
            Complex64,
            Complex128,
            F8E6M2,
            F8E8M0,
            Fp8E4M3FN,
            Fp8E4M3FNUZ,
            Fp8E5M2,
            Fp8E5M2FNUZ,
            Fp8E4M3B15,
        ] {
            assert_eq!(dtype_from_code(dtype_code(dt)), Some(dt), "{dt:?}");
        }
    }

    #[test]
    fn every_divisibility_spelling_round_trips() {
        // Deleting a `div_from_code` arm (d8, d4, d2, da) makes the bucket unparseable.
        for (code, d) in [
            ("d16", DivBucket::Div16),
            ("d8", DivBucket::Div8),
            ("d4", DivBucket::Div4),
            ("d2", DivBucket::Div2),
            ("da", DivBucket::Any),
        ] {
            assert_eq!(div_code(d), code);
            assert_eq!(div_from_code(code), Some(d), "{code}");
        }
    }

    #[test]
    fn every_contiguity_and_divisibility_parses_in_an_operand_field() {
        // `parse_operand` repeats the contiguity and divisibility tables; deleting
        // `ic`, `st` or `d2` there rejects a field the writer emits.
        for contig in ["co", "ic", "st", "br"] {
            for div in ["d16", "d8", "d4", "d2", "da"] {
                let field = format!("{contig}/00/v1/{div}/f/f32");
                assert!(parse_operand(&field).is_some(), "{field}");
            }
        }
    }

    #[test]
    fn axis_mask_ignores_axis_8_and_above() {
        // `axis < 8` -> `<=`: shifting a u8 by 8 overflows.
        let mut m = AxisMask::EMPTY;
        m.set(8);
        assert_eq!(m, AxisMask::EMPTY);
        assert!(!AxisMask(0xFF).is_set(8));
        assert!(AxisMask(0x80).is_set(7));
    }

    #[test]
    fn layout_orders_of_different_rank_or_permutation_differ() {
        // `eq -> true`, and `&&` -> `||` (equal rank, different permutation).
        assert_ne!(LayoutOrder::identity(2), LayoutOrder::identity(3));
        assert_ne!(LayoutOrder::from_perm(&[1, 0]), LayoutOrder::identity(2));
        assert_eq!(
            LayoutOrder::from_perm(&[1, 0]),
            LayoutOrder::from_perm(&[1, 0])
        );
    }

    #[test]
    fn order_digits_decode_only_true_permutations() {
        // `n == 0 || ..` -> `&&`: an empty order at rank 0.
        assert_eq!(order_from_digits("", 0), None);
        // `n > MAX_RANK` -> `==` / `>=`: a nine-axis order is out, an eight-axis one in.
        assert_eq!(order_from_digits("012345678", 9), None);
        assert_eq!(
            order_from_digits("01234567", 8),
            Some(LayoutOrder::identity(8))
        );
        // `1 << d` -> `1 >> d`: the duplicate check needs a distinct bit per digit.
        assert_eq!(order_from_digits("11", 2), None);
        assert_eq!(order_from_digits("22", 3), None);
        assert_eq!(
            order_from_digits("10", 2),
            Some(LayoutOrder::from_perm(&[1, 0]))
        );
    }

    #[test]
    fn try_new_bounds_rank_and_slice_lengths() {
        let f = ElementKind::F32;
        let long = [1i64; 9];
        // `rank > MAX_RANK` -> `>=`: rank 8 is legal, rank 9 is not.
        assert!(OperandDesc::try_new(8, &long, &long, f, 4).is_some());
        assert!(OperandDesc::try_new(9, &long, &long, f, 4).is_none());
        // Each `||` term alone, and `<` -> `>`: a too-short shape, a too-short stride list.
        assert!(OperandDesc::try_new(3, &[1, 2], &[1, 1, 1], f, 4).is_none());
        assert!(OperandDesc::try_new(3, &[1, 2, 3], &[1, 1], f, 4).is_none());
        assert!(OperandDesc::try_new(2, &[1, 2, 3], &[1, 1, 1], f, 4).is_some());
    }

    #[test]
    fn only_a_gemm_declares_a_weight() {
        // `contraction_declared && len >= 2` -> `||`.
        let a = od(&[8, 16], &[16, 1]);
        let b = od(&[16, 4], &[4, 1]);
        let c = od(&[8, 4], &[4, 1]);
        assert_eq!(
            CellFacts::from_op(OpCategory::BinaryElementwise, &[a, b, c]).weight_operand,
            None
        );
        assert_eq!(
            CellFacts::from_op(OpCategory::Gemm, &[a]).weight_operand,
            None
        );
        assert_eq!(
            CellFacts::from_op(OpCategory::Gemm, &[a, b, c]).weight_operand,
            Some(1)
        );
    }

    #[test]
    fn a_declared_weight_must_name_an_input() {
        // `weight + 1 >= len` -> `-` / `*`: the output slot is not a weight.
        let a = od(&[8, 16], &[16, 1]);
        let b = od(&[16, 4], &[4, 1]);
        let c = od(&[8, 4], &[4, 1]);
        assert!(derive_contraction(OpCategory::Gemm, &[a, b, c], 1).is_some());
        assert!(derive_contraction(OpCategory::Gemm, &[a, b, c], 2).is_none());
        assert!(derive_contraction(OpCategory::Gemm, &[a, b, c], 3).is_none());
    }

    #[test]
    fn reduce_axes_are_derived_only_for_a_keepdim_reduction() {
        let x = od(&[4, 8], &[8, 1]);
        let keep = od(&[4, 1], &[1, 1]);
        assert_eq!(
            derive_reduce_axes(OpCategory::Reduction, &[x, keep]),
            AxisMask(0b10)
        );
        // `op != Reduction || ..` -> `&&`: another op over the same shapes derives nothing.
        assert_eq!(
            derive_reduce_axes(OpCategory::BinaryElementwise, &[x, keep]),
            AxisMask::EMPTY
        );
        // `len < 2` -> `>`: three operands are still a reduction (input first, output last).
        assert_eq!(
            derive_reduce_axes(OpCategory::Reduction, &[x, x, keep]),
            AxisMask(0b10)
        );
        // `shape > 1` -> `>=`: an input axis of extent 1 is not a reduced axis.
        let thin = od(&[4, 1], &[1, 1]);
        assert_eq!(
            derive_reduce_axes(OpCategory::Reduction, &[thin, keep]),
            AxisMask::EMPTY
        );
    }

    #[test]
    fn inner_axis_is_the_last_axis_of_extent_above_one() {
        // `-> Some(1)`, and `> 1` -> `>= 1`.
        assert_eq!(inner_axis(&od(&[4, 1], &[1, 1])), Some(0));
        assert_eq!(inner_axis(&od(&[3, 4], &[4, 1])), Some(1));
        assert_eq!(inner_axis(&od(&[4], &[1])), Some(0));
        assert_eq!(inner_axis(&od(&[1, 1], &[1, 1])), None);
    }

    #[test]
    fn a_rank_1_operand_is_right_aligned_in_the_frame() {
        // `i - off` -> `i + off`: the operand's own axis for frame axis i is i - off.
        let wide = od(&[4, 8], &[8, 1]);
        let bias_bcast = od(&[8], &[0]);
        let bias_dense = od(&[8], &[1]);
        let frame = Frame::of(&[wide, bias_bcast]);
        // The absent leading axis counts as stride 0; the stride-0 own axis is axis 1.
        assert_eq!(frame.broadcast_mask(&bias_bcast), AxisMask(0b11));
        assert_eq!(frame.broadcast_mask(&bias_dense), AxisMask(0b01));
    }

    #[test]
    fn an_out_of_range_reduced_axis_is_reported_at_its_own_position() {
        // `&` -> `|` in the reported axis: bit 0 is in range at rank 2, bit 2 is not.
        let a = od(&[4, 8], &[8, 1]);
        let mut facts = CellFacts::new();
        facts.reduced_axes = AxisMask(0b101);
        assert_eq!(
            derive_structure_key(&[a, a], &facts, ArchSku::Sm89),
            Err(DeriveDecline::ReducedAxisOutOfRange { axis: 2 })
        );
    }

    #[test]
    fn a_decline_displays_something() {
        // `fmt -> Ok(Default::default())` writes nothing.
        let s = DeriveDecline::ReducedAxisOutOfRange { axis: 2 }.to_string();
        assert!(s.contains('2'), "{s}");
    }

    #[test]
    fn a_64_bit_index_cell_and_a_rank_8_cell_round_trip_through_a_token() {
        // Deleting the `ix64` arm; `rank > MAX_RANK` -> `>=`.
        let t = "sk8|ew1|f32|cuda:sm89|ix64|grid|r1|co/00/v1/da/f/f32|-";
        let k = StructureKey::from_token(t).expect("ix64 parses");
        assert_eq!(k.to_token(), t);
        let shape = [2i64; 8];
        let mut strides = [1i64; 8];
        for i in (0..7).rev() {
            strides[i] = strides[i + 1] * 2;
        }
        let a = OperandDesc::new(8, &shape, &strides, ElementKind::F32, 256);
        let k8 = structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89);
        assert_eq!(StructureKey::from_token(&k8.to_token()), Some(k8));
    }
}

#[cfg(test)]
mod codec_attribution_pins {
    //! Second batch from the 2026-10-17 audit of this file.
    use super::*;
    use crate::{ArchSku, OpCategory};

    #[test]
    fn a_reserved_dtype_in_a_contraction_group_is_named_not_merely_malformed() {
        // `Some(dt) if dt.is_reserved()` -> `false` falls through to `Ok`, so the
        // decline loses its §6.1-0001 attribution. One reserved spelling per slot.
        for field in [
            "ca/b/f8e4m3fnuz/f32/f32/st",
            "ca/b/f32/f8e4m3fnuz/f32/st",
            "ca/b/f32/f32/f8e4m3fnuz/st",
        ] {
            assert_eq!(
                attribute_bad_contraction(field, "co/00/v4/d16/f/f32"),
                Err(TokenDecline::ReservedDtype {
                    spelling: "f8e4m3fnuz".to_string()
                }),
                "{field}"
            );
        }
        // Control: the same field with no reserved dtype is not attributed.
        assert_eq!(
            attribute_bad_contraction("ca/b/f32/f32/f32/st", "co/00/v4/d16/f/f32"),
            Ok(())
        );
    }

    #[test]
    fn a_size_one_own_axis_counts_as_stride_zero_after_right_alignment() {
        // `od.shape[i - off]` -> `i + off` in `broadcast_mask`: the own axis of a
        // rank-1 `[1]` operand in a `[4, 8]` frame is axis 0 of the operand.
        let wide = OperandDesc::new(2, &[4, 8], &[8, 1], ElementKind::F32, 256);
        let one = OperandDesc::new(1, &[1], &[5], ElementKind::F32, 256);
        let frame = Frame::of(&[wide, one]);
        assert_eq!(frame.broadcast_mask(&one), AxisMask(0b11));
    }

    #[test]
    fn a_token_with_exactly_max_operands_parses() {
        // `fields.len() > MAX_OPERANDS` -> `>=`: the limit itself is legal.
        let a = OperandDesc::new(1, &[64], &[1], ElementKind::F32, 256);
        let ops = [a; MAX_OPERANDS];
        let k = structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89);
        assert_eq!(StructureKey::from_token(&k.to_token()), Some(k));
    }

    #[test]
    fn a_reduced_set_at_rank_zero_has_no_sentinel_spelling() {
        // `rank > 0` -> `>=`: at rank 0 the sentinel arithmetic underflows.
        assert_eq!(reduce_field_code(AxisMask(0b1), 0), "x01");
        assert_eq!(reduce_field_code(AxisMask::EMPTY, 0), "-");
    }
}
