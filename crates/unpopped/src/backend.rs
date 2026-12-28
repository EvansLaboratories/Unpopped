// SPDX-License-Identifier: MIT OR Apache-2.0
//! Backend abstraction — the one language-specific seam.
//!
//! Everything else in the crate (the [`crate::ir`] op IR and the schedule
//! decision in [`crate::plan`]) is language-agnostic. A [`Backend`] lowers a
//! neutral [`crate::plan::KernelPlan`] to concrete kernel source. CUDA is the
//! first impl (the CUDA backend); Slang / SPIR-V / Metal / CPU backends
//! slot in as additional impls without touching the core — which is what lets
//! this generator eventually target backends beyond CUDA (and move out of
//! Baracuda) without a rewrite.

use crate::ir::{
    ArithOp, BinaryOp, CastSpec, DagNode, ExprDag, NodeId, Numerics, QualOp, ScalarExpr, UnaryOp,
};
use unpopped_vocab::{ElementKind, TargetId};

/// What a generated kernel was baked against — its validity key.
///
/// A cached or persisted kernel outlives the call that produced it, and nothing
/// in `(name, source)` says which cell it implements. A cache keyed on the side,
/// by whatever the caller remembered, is correct only by convention — and
/// [`crate::jit::Compiler`] explicitly anticipates "a pre-built-variant cache"
/// slotting in, which is exactly where that convention would be relied on.
///
/// Fuel arrived at the general rule the expensive way — four silent, full-speed
/// wrong-answer incidents in two days, every one an artifact outliving something
/// it was baked against (model identity twice, a recorded CUDA graph, a KV
/// allocation). Their `14-lifecycle.md` states it as: *a held artifact's validity
/// key MUST name every such thing, or that thing MUST be unable to change for the
/// artifact's lifetime — enforced by construction, not by convention.* They
/// offered it as cross-project text; this is Unpopped honouring the "by
/// construction" half.
///
/// Which is why this is stamped by [`crate::generate`] and not by the backend.
/// The core holds the key and the backend identity at the one point both are
/// known, so a backend cannot stamp the wrong cell — or forget.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Provenance {
    /// The cell identity token this kernel was generated for.
    ///
    /// Carried as the token rather than a parsed key, byte-exact and never
    /// interpreted here — KISS-CLASSIFY-6.9-0002 opaque carry. Comparing it is a
    /// byte comparison (6.8-0002), never a subset or implication test.
    pub structure_key: String,
    /// [`Backend::name`] at generation time — the target language.
    pub backend: String,
    /// [`Backend::provider`] at generation time — who supplied the backend.
    pub provider: String,
    /// The generator that baked this kernel — `"unpopped <version>"`.
    ///
    /// [`Self::structure_key`] names **what was asked for**, not **what was
    /// produced**. Those come apart: change a lowering rule or an optimizer
    /// rewrite and the same request yields different code under an unchanged
    /// token. A consumer caching on the key alone would then serve a kernel baked
    /// by a generator that no longer exists, with nothing to detect it.
    ///
    /// Scope, stated precisely because it is easy to overclaim: caching on the key
    /// alone is *already* forbidden — KISS-Synth §6.7-0004 requires a cache hit to
    /// match `(structure_key, revision_hash)`, and this crate's
    /// `kernel_revision_hash` is FNV-1a over the emitted **source** (and the binary words when a backend supplies them), i.e. over the
    /// product rather than the recipe. A lowering change therefore already yields
    /// a different hash. So this field is **not** what closes that hole, and it is
    /// not a substitute for the revision hash.
    ///
    /// What it adds: an identity for the producer that survives where a
    /// source-text hash does not. When [`GeneratedKernel`] grows a non-source
    /// artifact — a SPIR-V word stream, a cubin — a hash over `source` covers
    /// nothing, and the same holds across the *compile* step, where identical
    /// source through a different toolchain version yields different device code
    /// under an unchanged source hash. It is also comparable without hashing.
    ///
    /// So the producer must version what it bakes, because only the producer knows
    /// what it bakes — a consumer cannot enumerate that, and the baked set changes
    /// on the producer's release cadence, not the consumer's. (Fuel reached this
    /// from the consumer side: an operand-identity check cannot detect a producer
    /// that started baking one more thing.)
    ///
    /// Deliberately coarse. The crate version over-invalidates — a release that
    /// changed no lowering still re-mints — and that is the intended trade: it is
    /// stamped automatically, so it cannot be forgotten, and it fails toward a
    /// needless rebuild rather than toward a stale kernel. A precise
    /// rules-digest could replace it later without changing this field's meaning.
    ///
    /// Coarse is right **here**, not universally, and the deciding variable is the
    /// cost of a *false* invalidation. For a generator that cost is a recompile,
    /// so over-invalidating is nearly free and unforgettable beats precise. For a
    /// consumer holding a live artifact it can be ruinous — Fuel measured a 223×
    /// reuse factor on a held decode plan, where a version-granularity stamp would
    /// fire every step and destroy the thing it protects. They needed precise
    /// never-recycled identity for the same rule. Do not copy this granularity
    /// across the seam; copy the obligation.
    pub generator: String,
}

/// A generated kernel: its exported symbol name and source text, and for a binary target the
/// compiled words.
///
/// `#[non_exhaustive]`: a backend artifact grows a structured payload (the Vulkane review's #1/#2 —
/// a SPIR-V `[u32]` word stream + an ABI/binding manifest can't ride a `String`). The word stream
/// landed in 0.37.1 as [`GeneratedKernel::with_words`]; the ABI/binding manifest is still ahead
/// (ROADMAP E5). Out-of-crate backends build kernels through [`GeneratedKernel::new`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GeneratedKernel {
    /// The exported (`extern "C"` or backend-equivalent) symbol name.
    pub name: String,
    /// The kernel source text, in the backend's language.
    pub source: String,
    /// Set by [`crate::generate`]; `None` on a fragment a backend built directly.
    /// Private so only the core can stamp it — see [`GeneratedKernel::provenance`].
    provenance: Option<Provenance>,
    /// The compiled binary (a SPIR-V word stream), for a target whose artifact is not text.
    words: Option<Vec<u32>>,
    /// What a consumer needs to launch the kernel, when the backend states it (a kernel from
    /// [`Backend::lower_kernel`]); `None` for an op kernel and for a backend that does not.
    interface: Option<crate::kernel_interface::KernelInterface>,
}

impl GeneratedKernel {
    /// The canonical constructor — the only way an out-of-crate [`Backend`] builds
    /// a `GeneratedKernel` (the struct is `#[non_exhaustive]`).
    ///
    /// The result carries no [`Provenance`]: a backend is producing a fragment,
    /// and it is [`crate::generate`] that knows which cell was asked for. That
    /// asymmetry is deliberate — see [`Provenance`].
    #[must_use]
    pub fn new(name: String, source: String) -> Self {
        Self {
            name,
            source,
            provenance: None,
            words: None,
            interface: None,
        }
    }

    /// The same kernel carrying its launch interface (see [`crate::kernel_interface`]). Not part of
    /// [`revision_hash`](Self::revision_hash): the emitter-set fields follow from the source the emitter wrote.
    #[must_use]
    pub fn with_interface(mut self, interface: crate::kernel_interface::KernelInterface) -> Self {
        self.interface = Some(interface);
        self
    }

    /// The launch interface, if the backend stated one.
    #[must_use]
    pub fn interface(&self) -> Option<&crate::kernel_interface::KernelInterface> {
        self.interface.as_ref()
    }

    /// The same kernel carrying the binary the target runs (a SPIR-V `[u32]` word stream).
    ///
    /// [`source`](Self::source) stays the human text the words were built from; the words ride
    /// beside it. They are part of the kernel's identity: [`GeneratedKernel::revision_hash`] covers
    /// them, so recompiling the same source into different words re-mints the revision.
    #[must_use]
    pub fn with_words(mut self, words: Vec<u32>) -> Self {
        self.words = Some(words);
        self
    }

    /// The compiled binary, if the backend produced one.
    #[must_use]
    pub fn words(&self) -> Option<&[u32]> {
        self.words.as_deref()
    }

    /// The revision hash the contract and the link registry carry: FNV-1a over the source, and,
    /// when [`words`](Self::words) is `Some`, over a tag and each word little-endian. A kernel
    /// without words hashes exactly as it did before 0.37.1.
    #[must_use]
    pub fn revision_hash(&self) -> u64 {
        crate::revision::revision_hash_of(&self.source, self.words())
    }

    /// What this kernel was baked against, or `None` if it is a raw fragment.
    ///
    /// `Some` exactly when the kernel came through [`crate::generate`] or
    /// [`crate::generate_variants`]. **Anything that caches, persists or ships a
    /// kernel should require `Some` and treat `None` as unfit** — a `None` kernel
    /// is one whose cell identity is known only to whoever happens to be holding
    /// it, which is the convention this type exists to replace.
    #[must_use]
    pub fn provenance(&self) -> Option<&Provenance> {
        self.provenance.as_ref()
    }

    /// Stamp the validity key. Crate-internal so the core is the only stamper.
    pub(crate) fn stamp(&mut self, p: Provenance) {
        self.provenance = Some(p);
    }
}

/// How a schedule variant's computed bits relate to the cell's default lowering.
/// Drives the selection policy (variants backlog doc): a [`VariantFidelity::BitIdentical`]
/// variant may be selected silently; anything else is selectable only through an
/// honest FKC contract (the caller's precision policy decides), never silently.
/// `#[non_exhaustive]`: the 3-way accumulator/order/compensated split (the
/// deferred fidelity work) adds variants; core matches them, backends only
/// produce them, so reserving room here is free.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VariantFidelity {
    /// Same result bits as the default lowering for every input.
    BitIdentical,
    /// Deterministic for a fixed launch configuration and binary, but **not
    /// bit-identical to the default lowering**, and not directed either way.
    ///
    /// # What this names, and what it deliberately does NOT
    ///
    /// It names the class **extensionally** — deterministic on fixed hardware,
    /// different bits from the default, undirected — and **asserts no mechanism**.
    ///
    /// **The only mechanism with a measured instance is a different operation
    /// association**: a split-K partial-sum tree vs the sequential fold.
    /// Floating-point add is non-associative, so the tree shape moves the bits.
    ///
    /// ⚠️ **A second mechanism is CONCEIVABLE and has NO measured instance:** a
    /// different *evaluation of an equal expression* — caching a value in shared
    /// memory where the default recomputes it, leaving the association identical.
    /// **It is recorded here as a hypothesis, not as an observation.**
    ///
    /// # ⚠️ The history, because this doc once asserted the opposite
    ///
    /// This variant was named **`ReassociatedDeterministic`** until 2026-09-06.
    /// The rename cited a baracuda measurement of a `smemrow` variant differing
    /// from its base on 12,283,172 of 16,777,216 elements — **and that
    /// measurement was RETRACTED on 2026-09-09 (baracuda#99, closed
    /// `not_planned`): it had been taken against `variants[1]`, which is `prec`,
    /// declared [`VariantFidelity::MorePrecise`], whose entire purpose is to
    /// differ.** Measured against `smemrow`'s own kernel: **0 ULP over
    /// 16,777,216 elements.** `smemrow` is `BitIdentical` and always was.
    ///
    /// ⚠️ **`unpopped 0.11.0` shipped with the retracted figure in this doc
    /// block and in its CHANGELOG.** A published version is immutable, so that
    /// copy stands and this correction reaches 0.12.0 onward.
    ///
    /// **The NAME is kept, and the reason is not inertia.** The old name asserted
    /// a mechanism for every member of the class; this one asserts none.
    /// **Removing an unsupported claim is not the same act as adding one** —
    /// reverting would re-assert "every member is a reassociation" on evidence no
    /// better than what was withdrawn. If the class turns out to be
    /// reassociation-only, this name is *less specific than it could be*, which
    /// is not the same as wrong.
    ///
    /// **A fifth variant would still be a distinction nobody could act on**
    /// (baracuda's argument, and it survives the retraction untouched): every
    /// member carries one policy — *never selected silently, only through an
    /// honest contract*.
    ///
    /// The FKC determinism spelling is unchanged: `same_hardware_bitwise`.
    DeterministicallyDivergent,
    /// **Run-to-run non-deterministic** (increment 5, SCATTER): the result bits
    /// vary *between launches of the same configuration* because the schedule
    /// accumulates through order-varying floating-point atomics (`atomicAdd` on
    /// an FP cell whose completion order the hardware does not fix), and FP add
    /// is non-associative. This is strictly weaker than
    /// [`Self::DeterministicallyDivergent`] (which is at least stable for a fixed
    /// launch): a `Nondeterministic` variant can differ from ITSELF run to run.
    ///
    /// Per the house variant-selection rule this may **never** be selected
    /// silently — only through an honest FKC contract whose determinism block
    /// flips to Fuel's `nondeterministic` spelling (and, per Fuel's precision
    /// coherence rule `fuel-dispatch fkc/validate.rs`, that contract must also
    /// carry `bit_stable_on_same_hardware: false` + `audited: true`). The
    /// deterministic default (a gather-sum or sorted-segment sweep — the bespoke
    /// `segment_sorted_kernel` precedent) stays the base route.
    Nondeterministic,
    /// **Strictly more accurate** than the default lowering, and deterministic.
    /// The default f32 reduction accumulates in `float` (error growing with the
    /// reduced length); this variant forces a `double` accumulator and a
    /// no-reassociation serial fold, yielding ~0.5 ULP(f32) of the correctly-
    /// rounded reduction — a *directed* "closer to the true reduction" guarantee.
    /// That directedness is the whole selection signal, and it is why this is
    /// neither [`Self::BitIdentical`] (it differs from the default bits, so it
    /// must never be chosen silently) nor [`Self::DeterministicallyDivergent`]
    /// (which is same-accuracy-different-rounding, undirected).
    ///
    /// The serial double fold is bitwise-reproducible on any IEEE-754 double
    /// hardware (fixed order, per-op-deterministic), so its determinism spelling
    /// is the strongest — `bitwise`, not `same_hardware_bitwise`. Selectable only
    /// through an honest FKC contract whose precision block advertises the tighter
    /// bound; the caller's precision policy decides.
    MorePrecise,
}

impl VariantFidelity {
    /// The Fuel FKC `determinism:` block spelling for this fidelity — the exact
    /// string Fuel's contract schema accepts (`fuel-dispatch fkc/schema.rs`:
    /// `bitwise` | `same_hardware_bitwise` | `nondeterministic`). Used when a
    /// variant's contract is emitted so the determinism block flips **honestly**
    /// with the schedule's numeric class (never a hardcoded `bitwise`).
    ///
    /// `Nondeterministic` maps to `nondeterministic`, which — per Fuel's
    /// precision coherence rule (`fkc/validate.rs` Rule 9) — additionally
    /// obligates the emitted precision block to declare
    /// `bit_stable_on_same_hardware: false` + `audited: true`.
    #[must_use]
    pub fn determinism_str(self) -> &'static str {
        match self {
            VariantFidelity::BitIdentical => "bitwise",
            VariantFidelity::DeterministicallyDivergent => "same_hardware_bitwise",
            VariantFidelity::Nondeterministic => "nondeterministic",
            // A serial double fold is reproducible across IEEE-754 hardware.
            VariantFidelity::MorePrecise => "bitwise",
        }
    }
}

/// One alternative schedule for a cell: a tagged set of kernels (most variants
/// are a single kernel; a split-K pair is two, in launch order) plus the launch
/// protocol the contract must carry. The ship-top-K policy: every validated
/// variant ships with its own contract under the same `accept.structure_key`;
/// the dispatch table records Baracuda's measured default, and Fuel remains the
/// runtime selector.
///
/// `#[non_exhaustive]`: a richer per-variant artifact (the Vulkane review's #1/#2
/// binding/ABI manifest) attaches here later; out-of-crate backends build variants
/// through [`Variant::new`] so that addition stays a minor version.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Variant {
    /// Short stable tag (`"base"`, `"splitk"`, `"unroll4"`, …). Rides in the
    /// generated symbol names and, eventually, contract front-matter (opaque on
    /// the wire — the entry point stays the true identity).
    pub tag: &'static str,
    /// The kernels implementing this variant, in launch order.
    pub kernels: Vec<GeneratedKernel>,
    /// Bit relationship to the default lowering.
    pub fidelity: VariantFidelity,
    /// Launch protocol (grids, workspace sizing, chunking) — contract-facing.
    pub launch_note: String,
}

impl Variant {
    /// The canonical constructor — the only way an out-of-crate [`Backend`] builds
    /// a `Variant` (the struct is `#[non_exhaustive]`).
    #[must_use]
    pub fn new(
        tag: &'static str,
        kernels: Vec<GeneratedKernel>,
        fidelity: VariantFidelity,
        launch_note: String,
    ) -> Self {
        Self {
            tag,
            kernels,
            fidelity,
            launch_note,
        }
    }
}

/// Why a [`Backend`] declined to lower a plan.
///
/// # Why lowering refuses in-band rather than panicking
///
/// A backend's legality surface is **its own**, and it is the only thing that
/// knows it. Before this existed, `lower` panicked, and the JIT kept the
/// `Synthesizer` boundary safe by pre-screening requests against
/// `jit::dtype_compatible` — a mirror of the neutral AOT plan gate, maintained
/// so a plan-gate `assert!` could not unwind into the caller.
///
/// That mirror covered *dtype and op* legality. It did not cover **schedule**
/// legality, because nothing in it asked whether the backend could emit the cell
/// the planner chose. A `u8` `Add` over 256 aligned elements plans to
/// `Vectorized { width: 8 }`, which the CpuC v1 emitter does not serve — so the
/// simplest region anyone would write panicked straight through `synthesize`.
/// Pinned by `tests/jit_never_unwinds.rs`.
///
/// The lesson is about *dimension*, not about vendors: a pre-screen can only
/// cover the axes someone thought to enumerate, whereas the backend refusing
/// in-band covers every axis by construction, because it is the thing that would
/// otherwise have failed.
///
/// The variants are **derived from the refusals that already existed** in
/// `cpu_c` and `slang` rather than invented, so every previous panic has a
/// natural home.
///
/// `detail` carries the human-readable reason the panic used to carry; it is for
/// diagnostics, never for matching. Callers that need to branch match the
/// variant.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LowerError {
    /// No scalar spelling for this dtype at all (`cpu_c` declining f16/bf16).
    UnsupportedDtype {
        /// The dtype the backend cannot spell.
        dtype: ElementKind,
        /// Why, in the backend's own words.
        detail: String,
    },
    /// The backend cannot emit this schedule (a scalar-only emitter handed a
    /// `Vectorized`/`Strided` cell).
    UnsupportedSchedule {
        /// Why, in the backend's own words.
        detail: String,
    },
    /// No spelling for an operation or expression node — an op with no intrinsic
    /// on this target, or one used at a dtype it has no lowering for.
    UnsupportedOp {
        /// Why, in the backend's own words.
        detail: String,
    },
    /// The plan's *shape* is outside what this backend emits — multi-output, a
    /// runtime scalar param, a hetero output dtype.
    UnsupportedPlanShape {
        /// Why, in the backend's own words.
        detail: String,
    },
    /// **No plan was built.** The op is inadmissible in the requested cell, so
    /// no backend was consulted.
    ///
    /// Distinct from every variant above, which are a *backend* refusing a plan
    /// that exists. This one is the plan gate refusing to make one. Folding it
    /// into [`Self::UnsupportedPlanShape`] would put "the backend cannot emit
    /// this" and "there is nothing to emit" under one label, leaving `detail` —
    /// diagnostics, never matched on — as the only way to tell them apart.
    ///
    /// Before 0.6.0 this case did not exist because the gate *panicked*, which
    /// KISS-EMIT §6.8-0004 forbids: on any input an emitter must return the
    /// typed decline instead.
    InadmissiblePlan {
        /// The gate's refusal, typed.
        source: crate::plan::PlanError,
    },
    /// **The backend does not lower a [`KernelFn`](crate::kernel::KernelFn)**, or lowers
    /// only part of the kernel layer and this kernel is outside it (a statement, a dtype,
    /// a memory space or a launch shape it has not been taught).
    ///
    /// This is [`Backend::lower_kernel`]'s own refusal, and its default. It is a separate
    /// variant on purpose: [`Self::UnsupportedOp`] means "no spelling for an expression
    /// node", and a caller that matches on it to retry another op must not be handed a
    /// backend that has no kernel path at all.
    UnsupportedKernel {
        /// Why, in the backend's own words.
        detail: String,
    },
}

impl From<crate::plan::PlanError> for LowerError {
    fn from(source: crate::plan::PlanError) -> Self {
        LowerError::InadmissiblePlan { source }
    }
}

/// What a [`Lowering`] seam returns: a spelling, **or a typed refusal to spell**.
///
/// # Why a decline is a SUCCESS value and not an error variant
///
/// The obvious design is one error enum with `Declined` and `Failed` variants.
/// **It is wrong, and the reason is `?`.** With a single error type,
/// `let s = spell(..)?;` compiles, reads naturally, and silently converts a
/// *decline* into a propagated *failure* — every call site has to remember to
/// discriminate, and the one that forgets is indistinguishable from the one that
/// didn't.
///
/// With `Result<Spelling, LowerError>`, `?` propagates only real failures and a
/// decline **forces a `match`**. That makes the lazy path the correct one, which
/// matters because the lazy path is the one that ships.
///
/// Owed to Vulkane, who had solved the same shape three times in their own crate:
/// `cooperative_matrix_properties()` returned a bare `Vec` where empty meant both
/// *"the device supports none"* and *"the query failed"*. It is now `Result<Vec<_>>`
/// — extension absent is `Ok(empty)`, missing entry point is `Err`. **"Supports
/// none" is an answer; "I could not ask" is a failure.**
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Spelling {
    /// The target-language text for this node.
    Spelled(String),
    /// This backend does not spell this — a **capability statement**, not a fault.
    Declined(Decline),
}

/// Why a [`Lowering`] seam declined, as a **matchable** value.
///
/// KISS-EMIT §6.8-0001 requires a **typed** decline. A `String` reason cannot be
/// matched on, so it cannot be the type — it can only ride along for diagnostics.
///
/// # This carries WHAT was declined, deliberately
///
/// Baracuda's cross-backend suite asserts *"Slang declines `Copysign`"* by
/// inspecting a panic payload, so that an unrelated crash cannot satisfy it. When
/// the panic became a typed value that discrimination had to survive, or their test
/// would have got **weaker at exactly the moment this API got better**.
/// `matches!(d, Decline::UnsupportedOp { op: BinaryOp::Copysign, .. })` is
/// strictly stronger than payload-string matching and is structurally
/// unsatisfiable by an unrelated failure.
///
/// `#[non_exhaustive]`: `NotExpressible` is deliberately here from the start so the
/// `supports_dtype` third state — supported / unsupported / **not expressible**
/// ([`DtypeSupport`]) — had a home before it was designed, without a second
/// breaking change.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Decline {
    /// The backend has no spelling for this op at all.
    UnsupportedOp {
        /// The op, so a caller can match on the specific refusal.
        op: DeclinedOp,
        /// Diagnostics only. Never match on this.
        why: String,
    },
    /// The backend spells this op, but not at this dtype.
    UnsupportedDtypeForOp {
        /// The op it otherwise spells.
        op: DeclinedOp,
        /// The dtype it will not spell it at.
        dtype: ElementKind,
        /// Diagnostics only. Never match on this.
        why: String,
    },
    /// The target language cannot express this at all, at any dtype — distinct
    /// from "this backend has not implemented it". The decline-side twin of
    /// [`DtypeSupport::NotExpressible`].
    NotExpressible {
        /// Diagnostics only. Never match on this.
        why: String,
    },
}

/// Which op a [`Decline`] is about, so the refusal is matchable rather than
/// described.
///
/// Deliberately **not** a `String`: a declined op named by text is a decline a
/// caller can only recognise by spelling, which is the thing this type exists to
/// stop.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeclinedOp {
    /// A [`UnaryOp`] the backend will not spell.
    Unary(UnaryOp),
    /// A [`BinaryOp`] the backend will not spell.
    Binary(BinaryOp),
    /// An [`ArithOp`] the backend will not spell.
    Arith(ArithOp),
    /// The ternary select.
    Select,
    /// The fused multiply-add ([`ScalarExpr::Fma`]).
    Fma,
    /// A three-operand integer operation ([`ScalarExpr::IntOp3`]).
    IntOp3,
    /// A value conversion ([`ScalarExpr::Cast`]).
    Cast,
    /// A bit reinterpretation ([`ScalarExpr::Bitcast`]).
    Bitcast,
    /// An integer-typed leaf or operation ([`ScalarExpr::CoordInt`],
    /// [`ScalarExpr::ConstInt`], or an `Add`/`Sub`/`Mul`/`Min`/`Max`/comparison/`Select`
    /// over integer operands).
    Integer,
    /// An operation under a rounding mode, flush-to-zero or approximate-form
    /// qualifier ([`ScalarExpr::Qualified`]).
    Qualified,
    /// A packed value or a lane of one ([`ScalarExpr::Pack`], [`ScalarExpr::Extract`]).
    Packed,
    /// A kernel-layer construct (`ScalarExpr::Local`); no emitter receives a kernel yet.
    Kernel,
    /// A constant literal.
    Constant,
    /// An input operand leaf the backend will not spell, by **operand index**.
    ///
    /// Carries the index because a leaf refusal is usually *positional* — "this
    /// emitter spells at most two operands" — and an index is matchable where a
    /// sentence about one is not.
    Leaf(u8),
    /// A per-row reduced-scalar leaf ([`ScalarExpr::Reduced`]), by index.
    Reduced(u8),
    /// An output-coordinate leaf ([`ScalarExpr::Coord`]), by axis.
    Coord(u8),
}

impl Spelling {
    /// The spelled text, or the decline.
    ///
    /// # Errors
    ///
    /// Returns the [`Decline`] unchanged when this is not a spelling. Provided so
    /// a caller that genuinely wants to treat a decline as terminal can say so in
    /// one place, rather than each call site inventing the conversion.
    pub fn spelled(self) -> Result<String, Decline> {
        match self {
            Spelling::Spelled(s) => Ok(s),
            Spelling::Declined(d) => Err(d),
        }
    }
}

impl From<Decline> for LowerError {
    /// A decline that reaches the top of a lowering becomes the emitter's typed
    /// decline (KISS-EMIT §6.8-0001/-0002), preserving which op refused.
    fn from(d: Decline) -> Self {
        match d {
            Decline::UnsupportedOp { op, why } => LowerError::UnsupportedOp {
                detail: format!("{op:?}: {why}"),
            },
            Decline::UnsupportedDtypeForOp { op, dtype, why } => LowerError::UnsupportedDtype {
                dtype,
                detail: format!("{op:?}: {why}"),
            },
            Decline::NotExpressible { why } => LowerError::UnsupportedOp {
                detail: format!("not expressible in this target language: {why}"),
            },
        }
    }
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedDtype { dtype, detail } => {
                write!(f, "unsupported dtype {dtype:?}: {detail}")
            }
            Self::UnsupportedSchedule { detail } => write!(f, "unsupported schedule: {detail}"),
            Self::UnsupportedOp { detail } => write!(f, "unsupported op: {detail}"),
            Self::UnsupportedPlanShape { detail } => write!(f, "unsupported plan shape: {detail}"),
            Self::InadmissiblePlan { source } => write!(f, "inadmissible plan: {source}"),
            Self::UnsupportedKernel { detail } => write!(f, "unsupported kernel: {detail}"),
        }
    }
}

impl std::error::Error for LowerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InadmissiblePlan { source } => Some(source),
            _ => None,
        }
    }
}

/// What a [`Backend`] says about spelling one dtype on one target.
///
/// **Three states, because `bool` collapsed two facts that need different
/// remedies** (issue #6, raised by Vulkane): "the device lacks it" and "this
/// vocabulary version cannot say" both read `false`, so a consumer could not tell
/// a permanent hardware limit from a temporary gap in a namespace vocabulary.
/// [`AccuracyKey`](crate::contract::AccuracyKey) and `required_fidelity` already
/// set the precedent of saying "undecided" rather than collapsing it.
///
/// `#[non_exhaustive]` so a fourth honest answer is not another breaking change;
/// out-of-crate matchers carry a wildcard arm, and should treat an unknown state
/// as not-supported.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DtypeSupport {
    /// The backend can spell this dtype on this target. Emit.
    Supported,
    /// The target (or this backend's own scope) lacks it. The remedy is
    /// different hardware or a different backend; waiting on a spec will not help.
    Unsupported,
    /// The target's vocabulary version has no way to say whether it is available.
    /// **Absence of a token here is silence, not denial.** The remedy is a
    /// vocabulary bump from the namespace's maintainer, not new hardware.
    NotExpressible,
}

impl DtypeSupport {
    /// `true` only for [`DtypeSupport::Supported`]. The old `bool` answer, for a
    /// caller that only needs to know whether to emit — an unknown future state
    /// is treated as not supported.
    #[must_use]
    pub fn is_supported(self) -> bool {
        matches!(self, DtypeSupport::Supported)
    }
}

/// What the caller of a lowering can do with the result. A backend that would emit something needing more refuses instead
/// (`docs/options-caller-caps.md`).
///
/// **The flag is a claim, not a check**: Unpopped cannot verify a caller really honours the interface. The point is the
/// default: [`CallerCaps::LEGACY`] is what [`Default`] gives and what [`crate::try_generate`] passes, so a caller written
/// before the interface existed is refused a shape that needs it, never mis-bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CallerCaps {
    /// The caller reads [`GeneratedKernel::interface`] and honours it: the `bindings` slots and the `params_block` layout.
    pub interface: bool,
}

impl CallerCaps {
    /// Binds buffers by the kernel's declaration order and passes no params block: every caller before this existed.
    pub const LEGACY: Self = Self { interface: false };

    /// This, with `interface` on.
    #[must_use]
    pub const fn with_interface(self) -> Self {
        Self { interface: true }
    }
}

impl Default for CallerCaps {
    fn default() -> Self {
        Self::LEGACY
    }
}

/// Lowers a neutral [`crate::plan::KernelPlan`] to concrete kernel source.
pub trait Backend {
    /// Short backend identifier / target language (e.g. `"cuda"`, `"cpu_c"`,
    /// `"slang"`). Canonicalized into the FKC `backend:` field.
    fn name(&self) -> &str;
    /// The **provider identity** — WHO supplies this backend, emitted verbatim as
    /// the FKC contract's `kernel_source:` provenance field (a field consumers may
    /// parse). This is distinct from [`Backend::name`] (the target language): the
    /// same neutral generator can be provided by different vendors, and a neutral
    /// core cannot know who its provider is, so each backend declares it. Required
    /// (no default) precisely so a new backend can't silently inherit the wrong
    /// provenance — the identity must be stated, not defaulted. Baracuda's CUDA
    /// backend returns `"baracuda"`; the generator's own in-tree reference backends
    /// (CpuC / Slang) return the generator's name.
    fn provider(&self) -> &str;
    /// Whether this backend spells integer `Div`, `Shl` and `Shr`, and an integer-typed constant
    /// ([`ScalarExpr::ConstInt`]) at an integer compute dtype, by the **total rule** of
    /// `docs/int-div-shift-semantics.md` (the single source: a zero divisor, `MIN / -1` and an
    /// out-of-range shift count have the defined results written there, and an integer remainder
    /// is the `Select` over the total `Div` that document gives). The default is `false`: the
    /// plan gate refuses integer `Div` and `ConstInt` at an integer compute dtype exactly as
    /// before, because a backend that spelled bare `/` would be undefined on a zero divisor.
    /// Override to `true` only after the backend's `arith`/`binary`/`const_int` seams spell the
    /// total rule and its boundary vectors pass. [`crate::try_generate`] reads this; the plan
    /// builders without a backend ([`crate::plan::try_build_plan`]) never assume it.
    fn total_integer_ops(&self) -> bool {
        false
    }
    /// Whether this backend spells a **sliced** row-streamed `RowReduce` input (ROADMAP E20, `docs/options-e20-strided-rowreduce.md`): a
    /// rank-2 input whose last axis has stride 1 and whose row stride `ld` is not the row length (`x[:, a:a+k]` of a wider matrix), read
    /// as `row * ld + j` instead of `row * k + j`. The default is `false`: the plan gate refuses such an input (`InadmissibleOpInCell`)
    /// exactly as before, because an emitter that spelled `row * k` would read the wrong elements without a sign. Override to `true` only
    /// after the backend's `RowReduce` lowering reads the row stride. A transposed, broadcast or flipped streamed input stays refused
    /// whatever this says.
    fn strided_row_reduce(&self) -> bool {
        false
    }
    /// Whether this backend spells a **sliced** streamed input of an innermost-axis `Scan` (ROADMAP E20): the layout of
    /// [`Self::strided_row_reduce`], read as `row * ld + j`. It is a separate opt-in because the two are separate lowerings. The default
    /// is `false`: the plan gate refuses such an input (`InadmissibleOpInCell`). Override to `true` only after the backend's `Scan`
    /// lowering reads the row stride. A transposed, broadcast or flipped streamed input, and a `Scan` off the innermost axis over a
    /// non-dense input, stay refused whatever this says.
    fn strided_scan(&self) -> bool {
        false
    }
    /// Whether this backend stores through an **output view** ([`OpDef::out_view`](crate::ir::OpDef::out_view), ROADMAP U125):
    /// element `sum_d c[d] * stride[d]` of the output for coordinate `c`, the output operand's own strides unread, and the output's
    /// base offset applied as without a view. The default is `false`: the plan gate refuses such an op (`InadmissibleOpInCell`),
    /// because an emitter that ignored the view would write the wrong elements without a sign. Override to `true` only after the
    /// backend's store reads [`KernelPlan::out_view`](crate::plan::KernelPlan::out_view).
    fn output_views(&self) -> bool {
        false
    }
    /// Lower a kernel plan to source, or say why it cannot.
    ///
    /// # Errors
    ///
    /// Returns [`LowerError`] when this backend has no lowering for the plan —
    /// an unspellable dtype, a schedule it does not emit, an op with no
    /// intrinsic on this target, or a plan shape outside its scope.
    ///
    /// **Refuse rather than approximate.** A backend that cannot spell something
    /// exactly must return `Err`, never fall through to a default that compiles
    /// but computes something else. That trades a visible refusal for a silent
    /// numerical bug, which is strictly worse — see the "decline, do not fall
    /// through" note in `tests/neutral_spelling.rs`.
    fn lower(&self, plan: &crate::plan::KernelPlan<'_>) -> Result<GeneratedKernel, LowerError>;
    /// [`Backend::lower`] for a caller that states what it can do with the result ([`CallerCaps`]).
    ///
    /// **Defaulted to `self.lower(plan)`, ignoring `caps`**, so every existing backend compiles and behaves unchanged. A
    /// backend that can emit a shape needing a caller that binds [`GeneratedKernel::interface`] overrides this, refuses
    /// with [`LowerError::UnsupportedPlanShape`] (naming the capability) when `!caps.interface`, and makes its `lower`
    /// `lower_with(plan, &CallerCaps::LEGACY)`.
    ///
    /// # Errors
    ///
    /// As [`Backend::lower`].
    fn lower_with(
        &self,
        plan: &crate::plan::KernelPlan<'_>,
        caps: &CallerCaps,
    ) -> Result<GeneratedKernel, LowerError> {
        let _ = caps;
        self.lower(plan)
    }
    /// Lower a kernel-layer [`KernelFn`](crate::kernel::KernelFn) to source, or say why it
    /// cannot (`docs/e1-emit-from-the-kernel-layer.md`; PM ruling 2026-10-30).
    ///
    /// **Defaulted, so every existing backend compiles unchanged and keeps `lower`.** The
    /// default is the typed refusal [`LowerError::UnsupportedKernel`]: no panic, and not
    /// [`LowerError::UnsupportedOp`], which would let a caller mistake "this backend has no
    /// kernel path" for "this expression node has no spelling".
    ///
    /// A backend that lowers kernels overrides this, checks the kernel with
    /// [`check_kernel`](crate::kernel::check_kernel) itself (its input is data, and the
    /// checker is the only gate), and refuses with `UnsupportedKernel` anything it has not
    /// been taught. **Refuse rather than approximate** applies as it does to `lower`.
    ///
    /// # Errors
    ///
    /// [`LowerError::UnsupportedKernel`] by default and for any kernel outside the backend's
    /// coverage; other variants as for [`Backend::lower`].
    fn lower_kernel(
        &self,
        kernel: &crate::kernel::KernelFn,
    ) -> Result<GeneratedKernel, LowerError> {
        Err(LowerError::UnsupportedKernel {
            detail: format!(
                "backend `{}` does not lower kernel-layer kernels (kernel `{}`)",
                self.name(),
                kernel.name
            ),
        })
    }
    /// Whether the backend can lower `dtype` **on `target`**. The JIT trust
    /// boundary checks this *before* [`Backend::lower`] so an unlowerable dtype
    /// is a typed decline, not a lowering panic. (AOT op authoring is trusted,
    /// so `lower` itself may still panic on a dtype it can't spell.)
    ///
    /// # Three answers ([`DtypeSupport`])
    ///
    /// This returned `bool` until 0.22.0. Answer [`DtypeSupport::NotExpressible`]
    /// only when the *target's vocabulary* cannot say (wait for a spec); answer
    /// [`DtypeSupport::Unsupported`] when the device or this backend lacks it
    /// (change hardware or backend). When unsure which, `Unsupported` is the safe
    /// answer: both decline, and only the remedy differs.
    ///
    /// # Why `target` is here
    ///
    /// This used to be `fn supports_dtype(&self, dtype) -> bool` — no target —
    /// so a backend could only answer **always** or **never**. For a dtype whose
    /// availability is target-conditional the sole *sound* unconditional answer
    /// is "never", because claiming it would emit a type the target cannot
    /// compile, which the "decline, do not fall through" rule forbids.
    ///
    /// That cost real coverage. Slang's own conformance docs say only
    /// `int`/`uint` (32-bit) are universally supported and *"the others depend on
    /// target + capabilities"* — so Slang **can** spell `i8`/`i16`/`u8`/`u16` on a
    /// capable target, and this crate was refusing them everywhere for want of a
    /// parameter.
    ///
    /// # Two blockers, and only one of them was ours
    ///
    /// Adding the parameter removes the **API** blocker. It does not by itself
    /// close the Slang gap, and saying otherwise would be the kind of claim this
    /// codebase measures rather than asserts: a backend still needs to know what
    /// a given `target` is *capable of*, and that vocabulary belongs to the
    /// namespace's maintainer (KISS-CLASSIFY §6.8-0004), not to us. Reading
    /// `vulkan:` capability sets by transcribing what we think they mean is
    /// exactly the coupling KISS #171 (a machine-readable per-namespace
    /// capability manifest) exists to remove.
    ///
    /// So: the mechanism is here now; a backend that has capability data may
    /// condition on it today, and the remaining declines are honest ones about
    /// missing *data* rather than a missing *parameter*.
    fn supports_dtype(&self, dtype: ElementKind, target: TargetId) -> DtypeSupport;
    /// The count-unit width the backend's emitter actually builds for `plan`:
    /// `1` means the kernel's `n` argument counts **elements** (a scalar
    /// lowering); `w > 1` means it counts `w`-element **vectors** (a vectorized
    /// or packed lowering, `n = elements / w`). Feeds the FKC contract's
    /// `count_unit:` line. Default `1` (scalar / element-counted); a vectorizing
    /// backend overrides it to mirror its emitter's dispatch exactly. CPU-C and
    /// Slang emit scalar kernels today, so they inherit the default.
    fn effective_count_width(&self, _plan: &crate::plan::KernelPlan<'_>) -> u32 {
        1
    }
    /// Alternative schedule variants for this plan's cell, beyond the default
    /// [`Backend::lower`] kernel. Default: none. Every returned variant must
    /// pass the same validation gate as the default (nvrtc/nvcc compile +
    /// numeric oracle + sanitizer where the schedule warrants) before it is
    /// shipped or ranked by the bench gate.
    ///
    /// # Errors
    ///
    /// Returns [`LowerError`] on the same terms as [`Backend::lower`]. Note that
    /// a backend with no variants returns `Ok(vec![])` — an empty variant set is
    /// a valid answer, not a refusal.
    fn lower_variants(
        &self,
        _plan: &crate::plan::KernelPlan<'_>,
    ) -> Result<Vec<Variant>, LowerError> {
        Ok(Vec::new())
    }
}

/// Backend-injected lowering closures for the **non-universal** parts of the
/// math. Parenthesization is universal and inlined directly; everything that
/// renders a target-language surface is a seam:
///
/// - `leaf` — how input operand `i`'s value is named (`in0[i]` scalar, `v0.x`
///   for a vector lane);
/// - `unary` — spells a [`UnaryOp`] over an already-lowered inner string
///   (`expf(...)` is CUDA-specific);
/// - `binary` — spells a non-infix [`BinaryOp`] over two operand strings
///   (`fmaxf(a, b)`, `powf(a, b)`);
/// - `arith` — spells the four **infix** arithmetic nodes.
///
/// # Infix is a seam because it is not universal
///
/// This doc used to say infix `+ - * /` was "universal across
/// CUDA/Slang/HLSL/Metal/GLSL and inlined directly". That is **false**, and the
/// counterexample is in this crate's own dtype set: for `c64`/`c128` the C
/// carrier is a struct, and a C compiler rejects operators on structs (MSVC
/// `C2088`; it rejects `_Complex` outright with `C2440`). `a + b` does not
/// render. That is why `arith` exists, and the claim is corrected here rather
/// than deleted because the sentence outlived the code that disproved it.
///
/// The universality of an operator is therefore a property of the operator
/// **and the dtype**, not of the operator alone — a distinction worth keeping in
/// view for anyone auditing which spellings may be driver-side.
///
/// `#[non_exhaustive]`: the seam set grows as non-C-family backends land (SPIR-V
/// needs no textual spelling for several of these, and per-storage-class access
/// is a known gap). Out-of-crate backends build one through [`Lowering::builder`],
/// so a new seam with a sensible default is a minor version rather than a break
/// of every emitter at once.
#[non_exhaustive]
pub struct Lowering<'a> {
    /// Operand-access spelling.
    pub leaf: &'a dyn Fn(u8) -> Result<Spelling, LowerError>,
    /// Per-row reduced-scalar spelling ([`ScalarExpr::Reduced`]). Only the
    /// `RowReduce` emitter produces a body containing a `Reduced` leaf; every other
    /// emitter passes a closure that panics (its bodies never contain one).
    pub reduced: &'a dyn Fn(u8) -> Result<Spelling, LowerError>,
    /// Output-coordinate spelling ([`ScalarExpr::Coord`], increment 0d): the
    /// per-axis coordinate of the output element, cast to the compute dtype
    /// (`(float)c{d}` in the CUDA strided emitter). Only the strided
    /// elementwise emitter materializes coordinates; every other emitter
    /// passes a panicking closure — the plan gate routes Coord bodies to
    /// `Schedule::Strided`, and those closures are the per-emitter backstop.
    pub coord: &'a dyn Fn(u8) -> Result<Spelling, LowerError>,
    /// Unary-op spelling.
    pub unary: &'a dyn Fn(UnaryOp, String) -> Result<Spelling, LowerError>,
    /// Binary-function-op spelling.
    pub binary: &'a dyn Fn(BinaryOp, String, String) -> Result<Spelling, LowerError>,
    /// Spelling for the four **infix arithmetic** nodes.
    ///
    /// Defaults to the C operator (`(a + b)`), which is right for every scalar
    /// dtype. A backend overrides it where the compute type is not something a C
    /// operator applies to — a complex struct being the case that forced the seam
    /// to exist.
    ///
    /// # Both walkers must honour it
    ///
    /// [`lower_expr`] and `lower_node` lower the same four nodes, and every
    /// real emitter goes through `lower_node` (via [`lower_dag`]) — `lower_expr`
    /// is the simple path. Wiring this seam into `lower_expr` alone left the
    /// production path spelling `(a * b)` on a struct, which C rejects. Anything
    /// added here must be added to both, and the differential end-to-end tests
    /// are what notice when it is not: a unit test that greps the emitted source
    /// for a helper NAME matches the helper's own definition and passes while the
    /// body still says `*`.
    pub arith: &'a dyn Fn(ArithOp, String, String) -> Result<Spelling, LowerError>,
    /// Ternary select spelling ([`ScalarExpr::Select`]) over the three
    /// already-lowered operand strings `(cond, a, b)`. Its own seam — the
    /// 2-operand `binary` closure cannot carry three operands, and the select
    /// spelling has its own bitwise contract (the arms must move raw bits, so
    /// it must NEVER route through a promote-demote wrapper; see
    /// `cuda::cuda_select`). Emitters whose bodies can never contain a Select
    /// (the packed f16/bf16 pair path — `body_packs` excludes it) pass a
    /// panicking closure, the `coord` precedent.
    pub select: &'a dyn Fn(String, String, String) -> Result<Spelling, LowerError>,
    /// Fused multiply-add spelling ([`ScalarExpr::Fma`]) over the three
    /// already-lowered operand strings `(a, b, c)`, meaning `a * b + c` with ONE
    /// rounding. Its own seam: `arith` rounds the product, so spelling an FMA as
    /// `Mul` then `Add` is a different (two-rounding) function. An emitter that
    /// cannot spell a true fused operation at the plan's dtype must decline, never
    /// substitute the two-rounding form. The default declines.
    pub fma: &'a dyn Fn(String, String, String) -> Result<Spelling, LowerError>,
    /// Value-conversion spelling ([`ScalarExpr::Cast`]) over the already-lowered
    /// operand, its source type and the requested conversion. The source type is a
    /// parameter because the spelling depends on both ends (float to int saturates,
    /// int to float rounds, narrowing float overflows) and an operand's type is
    /// not its text. An emitter that cannot spell the exact `(from, spec)` pair
    /// declines; it never substitutes a plain C cast, which has none of the
    /// requested rounding or saturation. The default declines.
    pub cast: &'a dyn Fn(String, ElementKind, CastSpec) -> Result<Spelling, LowerError>,
    /// Bit-reinterpretation spelling ([`ScalarExpr::Bitcast`]) over the operand
    /// text, its source type and the destination type. Must move bits without
    /// arithmetic (no pointer cast: strict aliasing). The default declines.
    pub bitcast: &'a dyn Fn(String, ElementKind, ElementKind) -> Result<Spelling, LowerError>,
    /// Qualified-operation spelling ([`ScalarExpr::Qualified`]) over the wrapped
    /// operation, its already-lowered operands (in operand order) and the
    /// [`Numerics`]. An emitter that cannot honour EVERY qualifier it is handed
    /// (the rounding mode, `ftz`, `approx`) must decline: lowering the bare
    /// operation would silently drop the qualifier and make it mean nothing. An
    /// `approx` it spells as the exact function is legitimate (the exact result is
    /// inside the bound), and its docs should say so. The default declines.
    pub qualified: &'a dyn Fn(QualOp, Vec<String>, Numerics) -> Result<Spelling, LowerError>,
    /// Integer output coordinate ([`ScalarExpr::CoordInt`]) of the given integer
    /// type: exact while the coordinate fits the type, and at a narrow type (`I8`, `I16`,
    /// `U8`, `U16`) wrapped at the type's width past it (coordinate 200 at `I8` is -56, as in the
    /// oracle), so spell the wrapped value or decline. The default declines: an emitter that materializes per-axis coordinates
    /// spells it without the float round-trip `coord` makes.
    pub coord_int: &'a dyn Fn(u8, ElementKind) -> Result<Spelling, LowerError>,
    /// Exact integer constant ([`ScalarExpr::ConstInt`]) of the given integer type.
    /// The default declines.
    pub const_int: &'a dyn Fn(i128, ElementKind) -> Result<Spelling, LowerError>,
    /// Integer-typed operation spelling: `(op, operand type, already-lowered operands)`
    /// (`Select` takes `(cond, a, b)`, the rest two). `Add`/`Sub`/`Mul` MUST wrap in
    /// two's complement at the type's width (C's signed overflow is undefined, so an
    /// emitter spells them through the unsigned type); `Select` tests the condition
    /// `!= 0` and moves the arm unconverted; a comparison yields the **compute** type's
    /// 1/0, as the float comparisons do. The default declines.
    pub int_op: &'a dyn Fn(IntOp, ElementKind, Vec<String>) -> Result<Spelling, LowerError>,
    /// The op's compute dtype, which the typed nodes need to infer an operand's
    /// type. `None` (the default) makes `Cast`/`Bitcast` decline: an emitter that
    /// spells them says so with `LoweringBuilder::compute_dtype`.
    pub compute: Option<ElementKind>,
    /// C-family type name of a value of the given type, used to declare a hoisted
    /// temporary whose type is not the compute type (the result of a `Cast` or
    /// `Bitcast`). `None` makes the node decline rather than guess a declaration.
    pub type_name: &'a dyn Fn(ElementKind) -> Option<String>,
    /// Spelling of a kernel-layer local ([`ScalarExpr::Local`]), by local id. Only
    /// [`Backend::lower_kernel`] produces a body containing one. The default declines (a
    /// `Local` outside a kernel has no meaning), as it did before the kernel layer had an
    /// emitter.
    pub local: &'a dyn Fn(u32) -> Result<Spelling, LowerError>,
    /// Spelling of a kernel-layer execution id ([`ScalarExpr::Exec`]), of type `U32`
    /// ([`crate::exec::ExecId`]). Only a launched [`Backend::lower_kernel`] has a meaning for one. The
    /// default declines (an `Exec` outside a launched kernel has none), as it did before an emitter
    /// spelled launches.
    pub exec: &'a dyn Fn(crate::exec::ExecId) -> Result<Spelling, LowerError>,
    /// The declared type of each kernel local, indexed by local id, so a typed node
    /// (`Cast`, `Bitcast`, an integer operation) over a `Local` can type its operand.
    /// Empty (the default) outside a kernel.
    pub locals: &'a [crate::types::Ty],
    /// Native vector spelling: `(op, lane type, lane count, already-lowered operands)`; see
    /// [`VectorOp`] for each form's operands. Optional: `None` (the default) leaves an
    /// `Extract` to be lowered lane by lane in the core. The core reaches it only with a
    /// declared compute dtype ([`LoweringBuilder::compute_dtype`]).
    ///
    /// A spelling MUST be bit-exact, lane for lane, with [`crate::types::lane_of`] of the
    /// same expression: integer `Add`/`Sub`/`Mul` wrap in two's complement at the lane
    /// width, `Fma` rounds once, `Min`/`Max` treat NaN and signed zero as the scalar seams
    /// do. An emitter that cannot do that for a form declines it; a declined `Extract`
    /// falls back to the scalar lane.
    pub vector: Option<VectorSeam<'a>>,
    /// C-family type name of a vector of `(lane type, lane count)`, used to declare a hoisted
    /// packed temporary. `None` (the default) inlines a shared packed value at each use.
    pub vector_type: &'a dyn Fn(ElementKind, u8) -> Option<String>,
    /// Constant-literal spelling ([`ScalarExpr::Const`]).
    ///
    /// A seam rather than a fixed call to [`const_lit`] because the correct
    /// spelling is **dtype-dependent and not universal**. [`const_lit`] renders an
    /// `f64` as a C double literal; that is wrong for an integer dtype (`3.0` in
    /// an `int` context), wrong for a backend whose literal syntax is not C's, and
    /// carries `NAN`/`INFINITY` macros that only exist in C.
    ///
    /// The default is [`const_lit`], which is what every in-tree emitter uses
    /// today, so opening this seam changed no emitted byte. The dtype-aware
    /// spelling is a deliberate follow-up that WILL move goldens — see the
    /// `const_lit` note about the optimizer's bit-preservation proofs, which are
    /// stated against the current double-promoted semantics and must be
    /// re-verified before the spelling changes.
    ///
    /// Backends capture the dtype the same way `unary`/`binary` do.
    pub constant: &'a dyn Fn(f64) -> Result<Spelling, LowerError>,
    /// How a hoisted temporary is **declared and assigned** — `(ctype, name, rhs)`
    /// to one prelude line.
    ///
    /// A seam rather than a fixed `format!` because the driver had exactly one
    /// target-specific line in it: `{ctype} {name} = {rhs};` is C-family syntax,
    /// and it sat in the language-neutral walker that every backend shares. Slang
    /// and CpuC both accept it, so **no in-tree test could ever see it** — the
    /// neutrality claim had no way to fail. A target whose declaration form is not
    /// `type name = rhs;` (an SSA/three-address ISA, a `let`-binding language)
    /// could not use `lower_dag` at all, and nothing said so.
    ///
    /// # What this does NOT make neutral
    ///
    /// Only the **declaration** half. `rhs` is still whatever the `binary`/`arith`
    /// seams spelled, and those compose *expressions* — `(a + b)`. A genuine
    /// three-address emitter needs the operand seams to emit instructions and
    /// return register names, which this seam does not reach. Stated because a
    /// half-closed leak described as closed is worse than an open one.
    ///
    /// The default is [`c_temp`], which is what every in-tree emitter uses, so
    /// opening this seam changed no emitted byte.
    pub temp: &'a dyn Fn(&str, &str, &str) -> String,
}

/// Defaults for the seams [`LoweringBuilder`] does not require.
///
/// The three panicking ones mirror what every in-tree emitter already passes by
/// hand: a body containing one of these leaves has been routed to an emitter that
/// cannot spell it, which is a plan-gate bug, not a user error. Defaulting them
/// means a backend that never sees such a body writes nothing, while one that
/// does still fails loudly instead of emitting something plausible.
/// The C-family declaration form for a hoisted temporary: `{ctype} {name} = {rhs};`.
///
/// The default for [`Lowering::temp`], and the reference spelling for any target
/// whose declaration syntax is C's. Exposed so a backend that wants to *wrap* the
/// C form (adding a qualifier, say) can call it rather than restate it.
#[must_use]
pub fn c_temp(ctype: &str, name: &str, rhs: &str) -> String {
    format!("{ctype} {name} = {rhs};")
}

mod default_seam {
    use super::{ArithOp, CastSpec, Decline, DeclinedOp, ElementKind, LowerError, Spelling};

    /// These three USED TO PANIC. They now return a typed decline, which is the
    /// KISS-EMIT §6.8-0004 fix: an emitter must not panic on any input, and a
    /// mis-routed body IS input.
    ///
    /// The reasoning that justified the panic is preserved and still true — a body
    /// containing one of these leaves has been routed to an emitter that cannot
    /// spell it, which is a plan-gate bug rather than a user error. **But "this is
    /// a bug" and "abort the process" are different claims.** A typed decline is
    /// strictly more informative than a panic: a caller can still treat it as
    /// fatal, and one that would rather report it can now do so. The panic took
    /// that choice away from every caller in order to make a point to one.
    pub(super) static REDUCED: fn(u8) -> Result<Spelling, LowerError> = |i| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Reduced(i),
            why: format!(
                "a Reduced({i}) leaf reached an emitter with no `reduced` seam. Only a                  row-reduction emitter produces such a body; either supply                  `.reduced(..)` or route this body to a reduction schedule."
            ),
        }))
    };
    pub(super) static LOCAL: fn(u32) -> Result<Spelling, LowerError> = |i| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Kernel,
            why: format!(
                "a kernel-layer Local({i}) reached an emitter with no `local` seam; a Local has                  meaning only inside `Backend::lower_kernel`, which supplies `.local(..)`"
            ),
        }))
    };
    pub(super) static EXEC: fn(crate::exec::ExecId) -> Result<Spelling, LowerError> = |id| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Kernel,
            why: format!(
                "a kernel-layer Exec({id:?}) reached an emitter with no `exec` seam; an Exec id has meaning only inside a launched `Backend::lower_kernel`, which supplies `.exec(..)`"
            ),
        }))
    };
    pub(super) static COORD: fn(u8) -> Result<Spelling, LowerError> = |d| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Coord(d),
            why: format!(
                "a Coord({d}) leaf reached an emitter with no `coord` seam. Coord bodies                  lower via a strided schedule only (a linear-index loop has no per-axis                  coordinates); either supply `.coord(..)` or route this body to                  Schedule::Strided."
            ),
        }))
    };
    pub(super) static SELECT: fn(String, String, String) -> Result<Spelling, LowerError> =
        |_c, _a, _b| {
            Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Select,
                why: "a Select reached an emitter with no `select` seam. Select has its own                       bitwise contract (its arms must move raw bits and must never route                       through a promote-demote wrapper), which is why it is not expressible                       through the 2-operand `binary` seam. Supply `.select(..)`."
                    .to_string(),
            }))
        };

    pub(super) static CAST: fn(String, ElementKind, CastSpec) -> Result<Spelling, LowerError> =
        |_x, from, spec| {
            Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Cast,
                why: format!(
                    "a Cast {from:?} -> {:?} reached an emitter with no `cast` seam. A plain \
                     C cast has none of the requested rounding or saturation, so it cannot \
                     stand in. Supply `.cast(..)`, or decline.",
                    spec.to
                ),
            }))
        };
    pub(super) static BITCAST: fn(
        String,
        ElementKind,
        ElementKind,
    ) -> Result<Spelling, LowerError> = |_x, from, to| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Bitcast,
            why: format!(
                "a Bitcast {from:?} -> {to:?} reached an emitter with no `bitcast` seam. \
                     Supply `.bitcast(..)`, or decline."
            ),
        }))
    };
    pub(super) static TYPE_NAME: fn(ElementKind) -> Option<String> = |_| None;
    pub(super) static VECTOR_TYPE: fn(ElementKind, u8) -> Option<String> = |_, _| None;

    pub(super) static COORD_INT: fn(u8, ElementKind) -> Result<Spelling, LowerError> = |d, t| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Integer,
            why: format!(
                "a CoordInt({d}, {t:?}) leaf reached an emitter with no `coord_int` seam.                  Supply `.coord_int(..)` on a strided emitter, or decline."
            ),
        }))
    };
    pub(super) static CONST_INT: fn(i128, ElementKind) -> Result<Spelling, LowerError> = |v, t| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Integer,
            why: format!(
                "a ConstInt({v}, {t:?}) leaf reached an emitter with no `const_int` seam.                  Supply `.const_int(..)`, or decline."
            ),
        }))
    };
    pub(super) static INT_OP: fn(
        super::IntOp,
        ElementKind,
        Vec<String>,
    ) -> Result<Spelling, LowerError> = |op, t, _operands| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Integer,
            why: format!(
                "an integer {op:?} at {t:?} reached an emitter with no `int_op` seam. C's                  signed overflow is undefined, so the plain operator cannot stand in. Supply                  `.int_op(..)`, or decline."
            ),
        }))
    };

    pub(super) static QUALIFIED: fn(
        crate::ir::QualOp,
        Vec<String>,
        crate::ir::Numerics,
    ) -> Result<Spelling, LowerError> = |op, _operands, n| {
        Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Qualified,
            why: format!(
                "a Qualified {op:?} ({n:?}) reached an emitter with no `qualified` seam. \
                     Lowering the bare operation would silently drop the rounding mode, \
                     ftz or approx qualifier. Supply `.qualified(..)`, or decline."
            ),
        }))
    };

    pub(super) static FMA: fn(String, String, String) -> Result<Spelling, LowerError> =
        |_a, _b, _c| {
            Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Fma,
                why: "a Fma reached an emitter with no `fma` seam. A fused multiply-add rounds                       once; `Mul` then `Add` rounds twice and is a different function, so it                       cannot be spelled through the `arith` seam. Supply `.fma(..)`, or                       decline."
                    .to_string(),
            }))
        };

    /// The C infix operator — right for every dtype whose compute type is a C
    /// scalar, which is all of them except the complex structs. Unlike the three
    /// above this is a working spelling rather than a refusal, because "spell it
    /// infix" is the correct answer almost everywhere and a backend should only
    /// have to say so when it is not.
    pub(super) static ARITH: fn(ArithOp, String, String) -> Result<Spelling, LowerError> =
        |op, a, b| Ok(Spelling::Spelled(format!("({a} {} {b})", op.c_operator())));

    /// The C-family declaration form. See [`super::Lowering::temp`].
    pub(super) static TEMP: fn(&str, &str, &str) -> String = super::c_temp;
    pub(super) static CONSTANT: fn(f64) -> Result<Spelling, LowerError> =
        |v| Ok(Spelling::Spelled(super::const_lit(v)));
}

/// Builds a [`Lowering`] — the only way an out-of-crate backend constructs one,
/// since [`Lowering`] is `#[non_exhaustive]`.
///
/// `leaf`, `unary` and `binary` are required because every backend has a real
/// answer for them. The rest default: `reduced`/`coord`/`select` to a panic naming
/// the missing seam (a body needing them has been mis-routed), and `constant` to
/// [`const_lit`].
pub struct LoweringBuilder<'a> {
    inner: Lowering<'a>,
}

impl<'a> Lowering<'a> {
    /// Start building a `Lowering` from the three seams every backend must answer.
    #[must_use]
    pub fn builder(
        leaf: &'a dyn Fn(u8) -> Result<Spelling, LowerError>,
        unary: &'a dyn Fn(UnaryOp, String) -> Result<Spelling, LowerError>,
        binary: &'a dyn Fn(BinaryOp, String, String) -> Result<Spelling, LowerError>,
    ) -> LoweringBuilder<'a> {
        LoweringBuilder {
            inner: Lowering {
                leaf,
                reduced: &default_seam::REDUCED,
                coord: &default_seam::COORD,
                local: &default_seam::LOCAL,
                exec: &default_seam::EXEC,
                locals: &[],
                unary,
                binary,
                arith: &default_seam::ARITH,
                select: &default_seam::SELECT,
                fma: &default_seam::FMA,
                cast: &default_seam::CAST,
                bitcast: &default_seam::BITCAST,
                qualified: &default_seam::QUALIFIED,
                coord_int: &default_seam::COORD_INT,
                const_int: &default_seam::CONST_INT,
                int_op: &default_seam::INT_OP,
                vector: None,
                vector_type: &default_seam::VECTOR_TYPE,
                compute: None,
                type_name: &default_seam::TYPE_NAME,
                constant: &default_seam::CONSTANT,
                temp: &default_seam::TEMP,
            },
        }
    }
}

impl<'a> LoweringBuilder<'a> {
    /// Per-row reduced-scalar spelling ([`ScalarExpr::Reduced`]).
    #[must_use]
    pub fn reduced(mut self, f: &'a dyn Fn(u8) -> Result<Spelling, LowerError>) -> Self {
        self.inner.reduced = f;
        self
    }
    /// Output-coordinate spelling ([`ScalarExpr::Coord`]).
    #[must_use]
    pub fn coord(mut self, f: &'a dyn Fn(u8) -> Result<Spelling, LowerError>) -> Self {
        self.inner.coord = f;
        self
    }
    /// Exact integer coordinate spelling ([`ScalarExpr::CoordInt`]); see
    /// [`Lowering::coord_int`].
    #[must_use]
    pub fn coord_int(
        mut self,
        f: &'a dyn Fn(u8, ElementKind) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.coord_int = f;
        self
    }
    /// Exact integer constant spelling ([`ScalarExpr::ConstInt`]); see
    /// [`Lowering::const_int`].
    #[must_use]
    pub fn const_int(
        mut self,
        f: &'a dyn Fn(i128, ElementKind) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.const_int = f;
        self
    }
    /// Integer-typed operation spelling; see [`Lowering::int_op`].
    #[must_use]
    pub fn int_op(
        mut self,
        f: &'a dyn Fn(IntOp, ElementKind, Vec<String>) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.int_op = f;
        self
    }
    /// Native vector spelling; see [`Lowering::vector`].
    #[must_use]
    pub fn vector(mut self, f: VectorSeam<'a>) -> Self {
        self.inner.vector = Some(f);
        self
    }
    /// Vector type names for hoisted packed temporaries; see [`Lowering::vector_type`].
    #[must_use]
    pub fn vector_type(mut self, f: &'a dyn Fn(ElementKind, u8) -> Option<String>) -> Self {
        self.inner.vector_type = f;
        self
    }
    /// Ternary select spelling ([`ScalarExpr::Select`]).
    #[must_use]
    pub fn select(
        mut self,
        f: &'a dyn Fn(String, String, String) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.select = f;
        self
    }
    /// Value-conversion spelling ([`ScalarExpr::Cast`]); see [`Lowering::cast`].
    #[must_use]
    pub fn cast(
        mut self,
        f: &'a dyn Fn(String, ElementKind, CastSpec) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.cast = f;
        self
    }
    /// Bit-reinterpretation spelling ([`ScalarExpr::Bitcast`]); see
    /// [`Lowering::bitcast`].
    #[must_use]
    pub fn bitcast(
        mut self,
        f: &'a dyn Fn(String, ElementKind, ElementKind) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.bitcast = f;
        self
    }
    /// Qualified-operation spelling ([`ScalarExpr::Qualified`]); see
    /// [`Lowering::qualified`].
    #[must_use]
    pub fn qualified(
        mut self,
        f: &'a dyn Fn(QualOp, Vec<String>, Numerics) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.qualified = f;
        self
    }
    /// Spelling of a kernel-layer `Local`; see [`Lowering::local`].
    #[must_use]
    pub fn local(mut self, f: &'a dyn Fn(u32) -> Result<Spelling, LowerError>) -> Self {
        self.inner.local = f;
        self
    }
    /// Spelling of a kernel-layer execution id; see [`Lowering::exec`].
    #[must_use]
    pub fn exec(
        mut self,
        f: &'a dyn Fn(crate::exec::ExecId) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.exec = f;
        self
    }
    /// Declared types of the kernel locals; see [`Lowering::locals`].
    #[must_use]
    pub fn local_types(mut self, tys: &'a [crate::types::Ty]) -> Self {
        self.inner.locals = tys;
        self
    }
    /// Declare the op's compute dtype so `Cast`/`Bitcast` operands can be typed; see
    /// [`Lowering::compute`].
    #[must_use]
    pub fn compute_dtype(mut self, dtype: ElementKind) -> Self {
        self.inner.compute = Some(dtype);
        self
    }
    /// C-family type names for hoisted typed temporaries; see
    /// [`Lowering::type_name`].
    #[must_use]
    pub fn type_name(mut self, f: &'a dyn Fn(ElementKind) -> Option<String>) -> Self {
        self.inner.type_name = f;
        self
    }
    /// Fused multiply-add spelling ([`ScalarExpr::Fma`]).
    #[must_use]
    pub fn fma(
        mut self,
        f: &'a dyn Fn(String, String, String) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.fma = f;
        self
    }
    /// Infix-arithmetic spelling ([`Lowering::arith`]). Defaults to the C
    /// operator, which is right for every dtype whose compute type is a C
    /// scalar.
    ///
    /// # This setter was missing, and that made the seam unreachable
    ///
    /// `Lowering` gained `arith` so a backend could spell arithmetic on a
    /// compute type no C operator applies to — a complex struct, where `a * b`
    /// is `error C2088`. The field landed; this method did not. Since `Lowering`
    /// is `#[non_exhaustive]`, the builder is *the only way* an out-of-crate
    /// backend constructs one, so for that whole window the newest seam existed
    /// and could not be reached from outside this crate.
    ///
    /// Nothing caught it because both in-tree emitters lived in this crate and
    /// wrote the struct literal directly. It surfaced the moment they moved out —
    /// as a compile error, immediately, which is the argument for the move.
    #[must_use]
    pub fn arith(
        mut self,
        f: &'a dyn Fn(ArithOp, String, String) -> Result<Spelling, LowerError>,
    ) -> Self {
        self.inner.arith = f;
        self
    }
    /// Constant-literal spelling ([`ScalarExpr::Const`]). Defaults to [`const_lit`].
    #[must_use]
    pub fn constant(mut self, f: &'a dyn Fn(f64) -> Result<Spelling, LowerError>) -> Self {
        self.inner.constant = f;
        self
    }
    /// How a hoisted temporary is declared and assigned ([`Lowering::temp`]).
    ///
    /// Supply this when the target's declaration form is not `type name = rhs;`.
    #[must_use]
    pub fn temp(mut self, f: &'a dyn Fn(&str, &str, &str) -> String) -> Self {
        self.inner.temp = f;
        self
    }
    /// Finish.
    #[must_use]
    pub fn build(self) -> Lowering<'a> {
        self.inner
    }
}

impl std::fmt::Debug for Lowering<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lowering").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for LoweringBuilder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoweringBuilder").finish_non_exhaustive()
    }
}

/// Spell an `f64` constant as a valid C literal. `{v:?}` emits `inf`/`NaN`, which
/// aren't valid C literals; map the non-finite cases to the standard macros.
///
/// # The f-suffix question is now a codegen concern, not a correctness one
///
/// This used to warn that the `f32` `f`-suffix vs double-promotion question was
/// "**not** purely a perf concern", because the optimizer's bit-preservation
/// contract was proven against double-promoted semantics. That reasoning has
/// been overtaken, in the right direction, by a fix one layer up.
///
/// [`crate::optimize::optimize`] now rounds every constant to the kernel's
/// **compute precision** — at ingest and after every fold (see
/// `optimize::Compute`, and the 1-ULP divergence it closes). So the value
/// reaching this function from an `f32` kernel is already `f32`-representable,
/// and `(float)(double)v == v` exactly for such a value. Emitting it as a plain
/// decimal that the C compiler converts to `float` is therefore lossless, with
/// or without the suffix.
///
/// What that leaves is a genuine codegen question — whether the emitted
/// arithmetic happens at `float` or gets double-promoted by C's usual
/// conversions — which affects instruction selection and speed, not the bits of
/// the constant itself.
///
/// The `--use_fast_math` warning still stands unchanged: that changes the
/// *arithmetic*, not the literal, and it invalidates the rule-set proofs
/// regardless of how constants are spelled.
#[must_use]
pub fn const_lit(v: f64) -> String {
    if v.is_nan() {
        "NAN".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "INFINITY".to_string()
        } else {
            "-INFINITY".to_string()
        }
    } else {
        format!("{v:?}")
    }
}

/// Unwrap a child's [`Spelling`], propagating a **decline** as this node's decline
/// and a **failure** via `?`.
///
/// This is the whole propagation rule in one place, and it exists so no walker arm
/// can get it subtly wrong. A declined child makes the parent declined -- it does
/// NOT become an error -- which is the distinction the type was introduced to
/// preserve: *"this backend does not spell that"* is an answer, not a fault.
macro_rules! spelled_or_return_decline {
    ($e:expr) => {
        match $e? {
            Spelling::Spelled(s) => s,
            declined @ Spelling::Declined(_) => return Ok(declined),
        }
    };
}

/// The decline for a packed value the emitter has no spelling for: no [`Lowering::vector`] seam,
/// or a form that seam does not carry.
fn packed_decline() -> Spelling {
    Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::Packed,
        why: "a packed value with no native spelling (`Lowering::vector`) reached an emitter"
            .to_string(),
    })
}

/// The [`Lowering::vector`] seam's signature.
pub type VectorSeam<'a> =
    &'a dyn Fn(VectorOp, ElementKind, u8, Vec<String>) -> Result<Spelling, LowerError>;

/// A native vector form the [`Lowering::vector`] seam spells. The lane type and count the seam is
/// given are those of the result (for [`VectorOp::Extract`], of the vector operand).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VectorOp {
    /// A vector of the operands, one scalar per lane, lane 0 first.
    Pack,
    /// The scalar lane of this index of the one vector operand.
    Extract(u8),
    /// Lane-wise `a + b`.
    Add,
    /// Lane-wise `a - b`.
    Sub,
    /// Lane-wise `a * b`.
    Mul,
    /// Lane-wise smaller of `a` and `b`.
    Min,
    /// Lane-wise larger of `a` and `b`.
    Max,
    /// Lane-wise `a * b + c`, rounded once.
    Fma,
    /// `(cond, a, b)`: the lane of `a` where the condition is not zero, else the lane of `b`, as the
    /// scalar `select` seam decides it.
    Select {
        /// `None`: one scalar condition selects the whole vector. `Some(t)`: the condition is a
        /// vector of the same lane count with lanes of `t`, and each lane selects for itself.
        mask: Option<ElementKind>,
    },
    /// Lane-wise conversion of the one vector operand, as the scalar `cast` seam converts a lane.
    Cast {
        /// Lane type of the operand.
        from: ElementKind,
        /// Destination lane type, rounding and saturation.
        spec: CastSpec,
    },
    /// The bits of the one scalar operand as a vector, lane 0 least significant
    /// ([`crate::types::bitcast_lane`]).
    BitcastPacked {
        /// Type of the scalar operand.
        from: ElementKind,
    },
}

/// An `Extract` through the native seam. `None`: no seam, or it declines, so the lane is lowered
/// as a scalar.
fn native_extract(
    e: &ScalarExpr,
    x: &ScalarExpr,
    i: u8,
    lo: &Lowering<'_>,
    child: &mut dyn FnMut(usize, &ScalarExpr) -> Result<Spelling, LowerError>,
) -> Option<Result<Spelling, LowerError>> {
    let compute = lo.compute?;
    let seam = lo.vector?;
    infer_lo(e, compute, lo).ok()?;
    let Ok(crate::types::Ty::Packed(elem, lanes)) =
        crate::types::infer_ty_in(x, compute, lo.locals)
    else {
        return None;
    };
    match child(0, x) {
        Ok(Spelling::Spelled(v)) => match seam(VectorOp::Extract(i), elem, lanes, vec![v]) {
            Ok(Spelling::Declined(_)) => None,
            done => Some(done),
        },
        Ok(Spelling::Declined(_)) => None,
        Err(err) => Some(Err(err)),
    }
}

/// The lowering of a packed-valued node, or of an `Extract` through the native seam. `None`: the
/// caller lowers `e` as it would any other node. A packed integer operation with no seam declines
/// here, because `int_node` does not type packed operands and `arith` is not the wrapping form.
/// `child` lowers the operand at an index of `e`'s children, so each walker keeps its own sharing.
fn packed_node(
    e: &ScalarExpr,
    lo: &Lowering<'_>,
    child: &mut dyn FnMut(usize, &ScalarExpr) -> Result<Spelling, LowerError>,
) -> Option<Result<Spelling, LowerError>> {
    use crate::types::Ty;
    let compute = lo.compute?;
    if let ScalarExpr::Extract(x, i) = e {
        return native_extract(e, x, *i, lo, child);
    }
    let (op, kids) = packed_operation(e, compute, lo)?;
    let Ok(Ty::Packed(elem, lanes)) = crate::types::infer_ty_in(e, compute, lo.locals) else {
        return None;
    };
    let Some(seam) = lo.vector else {
        let int = elem != compute && crate::types::is_cast_int(elem);
        let arithmetic = !matches!(op, VectorOp::Pack | VectorOp::BitcastPacked { .. });
        return (int && arithmetic).then(|| Ok(packed_decline()));
    };
    let mut operands = Vec::with_capacity(kids.len());
    for (n, k) in kids.into_iter().enumerate() {
        match child(n, k) {
            Ok(Spelling::Spelled(s)) => operands.push(s),
            declined_or_failed => return Some(declined_or_failed),
        }
    }
    Some(seam(op, elem, lanes, operands))
}

/// The vector operation a packed-valued node stands for, with the operands it takes, or `None` for any other node (and for a cast
/// or reinterpretation whose operand does not type as a packed value).
fn packed_operation<'e>(
    e: &'e ScalarExpr,
    compute: ElementKind,
    lo: &Lowering<'_>,
) -> Option<(VectorOp, Vec<&'e ScalarExpr>)> {
    use crate::types::Ty;
    Some(match e {
        ScalarExpr::Pack(xs) => (VectorOp::Pack, xs.iter().collect()),
        ScalarExpr::Add(a, b) => (VectorOp::Add, vec![a, b]),
        ScalarExpr::Sub(a, b) => (VectorOp::Sub, vec![a, b]),
        ScalarExpr::Mul(a, b) => (VectorOp::Mul, vec![a, b]),
        ScalarExpr::Binary(BinaryOp::Min, a, b) => (VectorOp::Min, vec![a, b]),
        ScalarExpr::Binary(BinaryOp::Max, a, b) => (VectorOp::Max, vec![a, b]),
        ScalarExpr::Fma(a, b, c) => (VectorOp::Fma, vec![a, b, c]),
        ScalarExpr::Select(c, a, b) => {
            let mask = match crate::types::infer_ty_in(c, compute, lo.locals) {
                Ok(Ty::Packed(t, _)) => Some(t),
                _ => None,
            };
            (VectorOp::Select { mask }, vec![c, a, b])
        }
        ScalarExpr::Cast(x, spec) => {
            let Ok(Ty::Packed(from, _)) = crate::types::infer_ty_in(x, compute, lo.locals) else {
                return None;
            };
            (VectorOp::Cast { from, spec: *spec }, vec![x])
        }
        ScalarExpr::BitcastPacked(x, ..) => {
            let from = infer_lo(x, compute, lo).ok()?;
            (VectorOp::BitcastPacked { from }, vec![x])
        }
        _ => return None,
    })
}

/// The scalar expression an `Extract` stands for ([`crate::types::lane_of`], the reference meaning the
/// oracle evaluates), so that an emitter with no packed form spells it lane by lane. `None`, and the
/// caller declines, unless the emitter declared a compute dtype, the node types, and the lane has a
/// scalar form (a packed local has none here).
fn scalar_lane(e: &ScalarExpr, lo: &Lowering<'_>) -> Option<ScalarExpr> {
    let ScalarExpr::Extract(x, i) = e else {
        return None;
    };
    let compute = lo.compute?;
    infer_lo(e, compute, lo).ok()?;
    crate::types::lane_of(&unbitcast(x, compute, lo)?, *i).ok()
}

/// `e` with every `BitcastPacked` written as the `Pack` of its lanes ([`crate::types::bitcast_lane`]), so that
/// [`crate::types::lane_of`] can take a lane of it. `None` when a lane has no scalar form.
fn unbitcast(e: &ScalarExpr, compute: ElementKind, lo: &Lowering<'_>) -> Option<ScalarExpr> {
    let ScalarExpr::BitcastPacked(y, elem, lanes) = e else {
        return crate::types::map_children(e, &mut |c| unbitcast(c, compute, lo).ok_or(())).ok();
    };
    let y = unbitcast(y, compute, lo)?;
    let from = infer_lo(&y, compute, lo).ok()?;
    (0..*lanes)
        .map(|j| crate::types::bitcast_lane(&y, from, (*elem, *lanes), j))
        .collect::<Option<_>>()
        .map(ScalarExpr::Pack)
}

/// The decline for a `Qualified` node wrapping something that is not a qualifiable
/// operation (the plan gate rejects this before any lowering, so reaching it means a
/// hand-built body skipped the gate).
fn qualified_child_decline(n: Numerics) -> Spelling {
    Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::Qualified,
        why: format!(
            "a Qualified node ({n:?}) wraps an expression that is not one of the \
             qualifiable operations (Add, Sub, Mul, Div, Fma, Sqrt, Rsqrt, Recip, \
             Exp2, Log2)"
        ),
    })
}

/// The decline for a stated [`Numerics::max_ulp`] on an operation no spelling is known to meet.
fn stated_ulp_decline(op: QualOp, n: Numerics) -> Spelling {
    Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::Qualified,
        why: format!(
            "a Qualified {op:?} states an accuracy bound ({n:?}) that no spelling here is known \
             to meet; only the correctly rounded operations (Add, Sub, Mul, Div, Fma, Sqrt, not \
             approx) meet one by definition"
        ),
    })
}

/// An integer-typed operation the `int_op` seam spells (`Add`, `Sub`, `Mul`, `Min`, `Max`,
/// `Select` and the comparisons, over integer operands). See [`Lowering::int_op`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntOp {
    /// Wrapping sum.
    Add,
    /// Wrapping difference.
    Sub,
    /// Wrapping product.
    Mul,
    /// Smaller of two.
    Min,
    /// Larger of two.
    Max,
    /// `(cond, a, b)`: `a` when `cond != 0`, else `b`; the arms are integers, the
    /// condition any scalar.
    Select,
    /// A comparison (`CmpEq` .. `CmpGe`) of two integers, yielding the compute type's 1/0.
    Cmp(BinaryOp),
    /// `a / b`, total (`docs/int-div-shift-semantics.md`: a zero divisor and `MIN / -1` give `a`). Kernel layer only (U19).
    Div,
    /// `a << b`, the count read as unsigned bits modulo the promoted width. Kernel layer only.
    Shl,
    /// `a >> b`, arithmetic on a signed type and logical on an unsigned one, the count as for `Shl`. Kernel layer only.
    Shr,
    /// `a & b`. Kernel layer only.
    BitAnd,
    /// `a | b`. Kernel layer only.
    BitOr,
    /// `a ^ b`. Kernel layer only.
    BitXor,
}

/// The integer form of `op`, when it has one.
fn int_op_of(op: BinaryOp) -> Option<IntOp> {
    match op {
        BinaryOp::Max => Some(IntOp::Max),
        BinaryOp::Min => Some(IntOp::Min),
        o if o.is_cmp() => Some(IntOp::Cmp(o)),
        BinaryOp::Shl => Some(IntOp::Shl),
        BinaryOp::Shr => Some(IntOp::Shr),
        BinaryOp::BitAnd => Some(IntOp::BitAnd),
        BinaryOp::BitOr => Some(IntOp::BitOr),
        BinaryOp::BitXor => Some(IntOp::BitXor),
        _ => None,
    }
}

/// How an integer-routed node is described: the op, its operand type, its operands.
type IntForm<K> = (IntOp, ElementKind, Vec<K>);

/// Decide whether an operation over `types` (the VALUE operands' inferred types, `None` for
/// an operand that does not type) is integer. `None`: no operand is a non-compute integer,
/// so the node is untyped lowering's. `Some(Err(why))`: some operand is, but the operands
/// do not all share one type, so the node is ill-typed and must decline, not be spelled by
/// `arith`/`select` or by `int_op` at the first operand's type. `Some(Ok(t))`: all `t`.
fn int_route(
    compute: ElementKind,
    types: &[Option<ElementKind>],
) -> Option<Result<ElementKind, String>> {
    let is_int =
        |t: &Option<ElementKind>| t.is_some_and(|t| t != compute && crate::types::is_cast_int(t));
    if !types.iter().any(is_int) {
        return None;
    }
    let first = types[0];
    match first {
        Some(t) if types.iter().all(|x| *x == first) => return Some(Ok(t)),
        _ => {}
    }
    Some(Err(format!(
        "an integer operation has mixed operand types {types:?}: there is no implicit          promotion, so the node is ill-typed (the plan gate refuses it; an emitter that          skips the gate gets this decline instead of a miscompile)"
    )))
}

/// `Some(Ok((op, type, operands)))` when `e` is an operation over INTEGER-typed operands
/// (type != the declared compute dtype), which the `int_op` seam spells instead of
/// `arith`/`binary`/`select`. `Some(Err(why))` when its operands mix integer and other
/// types. `None` for everything else, including every expression of an emitter that
/// declared no compute dtype, so untyped lowering is untouched. EVERY value operand is
/// typed (a Select's condition may be any scalar and is not).
fn int_node<'e>(
    e: &'e ScalarExpr,
    lo: &Lowering<'_>,
) -> Option<Result<IntForm<&'e ScalarExpr>, String>> {
    let compute = lo.compute?;
    let (op, kids): (IntOp, Vec<&ScalarExpr>) = match e {
        ScalarExpr::Add(a, b) => (IntOp::Add, vec![a, b]),
        ScalarExpr::Sub(a, b) => (IntOp::Sub, vec![a, b]),
        ScalarExpr::Mul(a, b) => (IntOp::Mul, vec![a, b]),
        ScalarExpr::Div(a, b) => (IntOp::Div, vec![a, b]),
        ScalarExpr::Binary(op, a, b) => (int_op_of(*op)?, vec![a, b]),
        ScalarExpr::Select(c, a, b) => (IntOp::Select, vec![c, a, b]),
        _ => return None,
    };
    let value = if matches!(op, IntOp::Select) { 1 } else { 0 };
    let types: Vec<Option<ElementKind>> = kids[value..]
        .iter()
        .map(|k| infer_lo(k, compute, lo).ok())
        .collect();
    Some(int_route(compute, &types)?.map(|t| (op, t, kids)))
}

/// [`int_node`] for a DAG node: the operands are node ids.
fn int_node_of_dag(
    dag: &ExprDag,
    n: &DagNode,
    lo: &Lowering<'_>,
) -> Option<Result<IntForm<NodeId>, String>> {
    let compute = lo.compute?;
    let (op, kids): (IntOp, Vec<NodeId>) = match *n {
        DagNode::Add(a, b) => (IntOp::Add, vec![a, b]),
        DagNode::Sub(a, b) => (IntOp::Sub, vec![a, b]),
        DagNode::Mul(a, b) => (IntOp::Mul, vec![a, b]),
        DagNode::Div(a, b) => (IntOp::Div, vec![a, b]),
        DagNode::Binary(op, a, b) => (int_op_of(op)?, vec![a, b]),
        DagNode::Select(c, a, b) => (IntOp::Select, vec![c, a, b]),
        _ => return None,
    };
    let value = if matches!(op, IntOp::Select) { 1 } else { 0 };
    let types: Vec<Option<ElementKind>> = kids[value..]
        .iter()
        .map(|&k| infer_lo(&dag.node_expr(k), compute, lo).ok())
        .collect();
    Some(int_route(compute, &types)?.map(|t| (op, t, kids)))
}

/// The decline for [`ScalarExpr::IntOp3`], which only an NVIDIA emitter spells.
fn int_op3_decline() -> Spelling {
    Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::IntOp3,
        why: "a three-operand integer operation (IntOp3) is lowered by an NVIDIA emitter only"
            .to_string(),
    })
}

/// The decline an ill-typed integer node becomes.
fn mixed_int_decline(why: String) -> Spelling {
    Spelling::Declined(Decline::UnsupportedOp {
        op: DeclinedOp::Integer,
        why,
    })
}

/// [`crate::types::infer`] with the kernel locals `lo` declares, so a `Local` operand has a type.
fn infer_lo(
    e: &ScalarExpr,
    compute: ElementKind,
    lo: &Lowering<'_>,
) -> Result<ElementKind, crate::types::TypeError> {
    match crate::types::infer_ty_in(e, compute, lo.locals)? {
        crate::types::Ty::Scalar(t) => Ok(t),
        crate::types::Ty::Packed(_, lanes) => Err(crate::types::TypeError::PackedResult { lanes }),
    }
}

/// The type of a `Cast`/`Bitcast` operand, or the typed decline that says why it
/// cannot be known (no declared compute dtype, or an ill-typed operand).
fn typed_source(
    x: &ScalarExpr,
    lo: &Lowering<'_>,
    op: DeclinedOp,
) -> Result<ElementKind, Spelling> {
    let Some(compute) = lo.compute else {
        return Err(Spelling::Declined(Decline::UnsupportedOp {
            op,
            why: "Cast/Bitcast reached an emitter that declared no compute dtype \
                  (`LoweringBuilder::compute_dtype`), so the operand's type is unknown"
                .to_string(),
        }));
    };
    infer_lo(x, compute, lo).map_err(|e| {
        Spelling::Declined(Decline::UnsupportedOp {
            op,
            why: format!("ill-typed Cast/Bitcast operand: {e:?}"),
        })
    })
}

/// Lower a [`ScalarExpr`] tree to a backend expression string via `lo`'s seams.
///
/// Structural: a subtree reachable by two paths is re-rendered once per path. For
/// shared-interior dedup (emit a value once as a `tmp`), lower an [`ExprDag`] via
/// [`lower_dag`] instead — this remains the inlining primitive both paths share
/// (single-use nodes lower identically through either).
///
/// # Errors
///
/// Propagates a [`LowerError`] from a seam that genuinely failed. A seam that
/// **declined** is not an error: it surfaces as `Ok(Spelling::Declined(..))`, so a
/// caller must match rather than `?` past a capability statement.
pub fn lower_expr(e: &ScalarExpr, lo: &Lowering<'_>) -> Result<Spelling, LowerError> {
    macro_rules! sp {
        ($x:expr) => {
            spelled_or_return_decline!(lower_expr($x, lo))
        };
    }
    if let Some(done) = packed_node(e, lo, &mut |_, k| lower_expr(k, lo)) {
        return done;
    }
    if let Some(form) = int_node(e, lo) {
        let (op, t, kids) = match form {
            Ok(f) => f,
            Err(why) => return Ok(mixed_int_decline(why)),
        };
        let mut operands = Vec::with_capacity(kids.len());
        for k in kids {
            operands.push(sp!(k));
        }
        return (lo.int_op)(op, t, operands);
    }
    Ok(match e {
        ScalarExpr::CoordInt(d, t) => return (lo.coord_int)(*d, *t),
        ScalarExpr::ConstInt(v, t) => return (lo.const_int)(*v, *t),
        ScalarExpr::Input(i) => return (lo.leaf)(*i),
        ScalarExpr::Reduced(i) => return (lo.reduced)(*i),
        ScalarExpr::Coord(d) => return (lo.coord)(*d),
        ScalarExpr::Param(i) => Spelling::Spelled(format!("p{i}")),
        ScalarExpr::Const(v) => return (lo.constant)(*v),
        ScalarExpr::Unary(op, x) => {
            let x = sp!(x);
            return (lo.unary)(*op, x);
        }
        ScalarExpr::Binary(op, a, b) => {
            let (a, b) = (sp!(a), sp!(b));
            return (lo.binary)(*op, a, b);
        }
        ScalarExpr::Select(c, a, b) => {
            let (c, a, b) = (sp!(c), sp!(a), sp!(b));
            return (lo.select)(c, a, b);
        }
        ScalarExpr::Fma(a, b, c) => {
            let (a, b, c) = (sp!(a), sp!(b), sp!(c));
            return (lo.fma)(a, b, c);
        }
        ScalarExpr::IntOp3(..) => return Ok(int_op3_decline()),
        ScalarExpr::Cast(x, spec) => {
            let from = match typed_source(x, lo, DeclinedOp::Cast) {
                Ok(t) => t,
                Err(declined) => return Ok(declined),
            };
            let x = sp!(x);
            return (lo.cast)(x, from, *spec);
        }
        ScalarExpr::Bitcast(x, to) => {
            let from = match typed_source(x, lo, DeclinedOp::Bitcast) {
                Ok(t) => t,
                Err(declined) => return Ok(declined),
            };
            let x = sp!(x);
            return (lo.bitcast)(x, from, *to);
        }
        ScalarExpr::ExternPure { .. } => {
            panic!("an ExternPure is hoisted out of a kernel before lowering")
        }
        ScalarExpr::Extract(..) => match scalar_lane(e, lo) {
            Some(lane) => return lower_expr(&lane, lo),
            None => return Ok(packed_decline()),
        },
        ScalarExpr::Pack(_) | ScalarExpr::BitcastPacked(..) => return Ok(packed_decline()),
        ScalarExpr::Aggregate(_) | ScalarExpr::Field(..) => {
            panic!("an aggregate is resolved out of a kernel before lowering")
        }
        ScalarExpr::Local(i) => return (lo.local)(*i),
        ScalarExpr::Exec(id) => return (lo.exec)(*id),
        ScalarExpr::Qualified(x, n) => {
            let Some((op, kids)) = QualOp::of(x) else {
                return Ok(qualified_child_decline(*n));
            };
            if n.max_ulp.is_some() && !op.meets_stated_ulp(*n) {
                return Ok(stated_ulp_decline(op, *n));
            }
            let mut operands = Vec::with_capacity(kids.len());
            for k in kids {
                operands.push(sp!(k));
            }
            return (lo.qualified)(op, operands, *n);
        }
        ScalarExpr::Add(a, b) => {
            let (a, b) = (sp!(a), sp!(b));
            return (lo.arith)(ArithOp::Add, a, b);
        }
        ScalarExpr::Sub(a, b) => {
            let (a, b) = (sp!(a), sp!(b));
            return (lo.arith)(ArithOp::Sub, a, b);
        }
        ScalarExpr::Mul(a, b) => {
            let (a, b) = (sp!(a), sp!(b));
            return (lo.arith)(ArithOp::Mul, a, b);
        }
        ScalarExpr::Div(a, b) => {
            let (a, b) = (sp!(a), sp!(b));
            return (lo.arith)(ArithOp::Div, a, b);
        }
    })
}

/// Lower an [`ExprDag`] to `(prelude, root_ref)`.
///
/// `prelude` is the block of `<ctype> tmpN = <expr>;` statements — one per shared
/// non-leaf node, in topological order (a `tmp`'s RHS references only earlier
/// `tmp`s / inlined leaves) — that the caller emits before the use site.
/// `root_ref` names the DAG's output value.
///
/// A node with `consumers <= 1`, or any leaf, is **inlined** at its use site;
/// only a shared *interior* (`consumers > 1`, non-leaf) is hoisted. So for a body
/// with no shared interior the prelude is empty and `root_ref` is byte-identical
/// to [`lower_expr`] — the DAG is transparent for every single-use body, which is
/// the no-regression guarantee for existing goldens.
///
/// # Errors
///
/// Propagates a [`LowerError`] from a seam that genuinely failed. A seam that
/// **declined** is not an error — it surfaces as `Ok(Spelling::Declined(..))`, so
/// a caller must match rather than `?` its way past a capability statement.
pub fn lower_dag(
    dag: &ExprDag,
    ctype: &str,
    lo: &Lowering<'_>,
) -> Result<(Vec<String>, String), LowerError> {
    let mut refs: Vec<Option<String>> = vec![None; dag.len()];
    let mut prelude: Vec<String> = Vec::new();
    let policy = HoistPolicy {
        hoist_all: false,
        hoist_shared_leaves: false,
        extra_uses: &[],
    };
    // A decline becomes a LowerError HERE and not at the seam. That is the whole
    // boundary: at a seam, "I do not spell that" is an answer and must not be
    // `?`-able into a failure. At the top of a lowering it is terminal -- the body
    // cannot be emitted -- and LowerError's Unsupported* variants ARE the emitter's
    // typed-decline vocabulary (KISS-EMIT 6.8-0002). So the conversion happens once,
    // in one place, rather than each backend inventing it.
    let root = lower_node(dag, dag.root(), ctype, lo, &mut refs, &mut prelude, &policy)?
        .spelled()
        .map_err(LowerError::from)?;
    Ok((prelude, root))
}

/// Hoisting policy for [`lower_node`] — how aggressively a value is bound to a
/// named `tmp` vs inlined at its use site.
struct HoistPolicy<'u> {
    /// Hoist EVERY non-leaf (the packed pair-split path — see [`lower_dag_all`]).
    hoist_all: bool,
    /// Also hoist a **shared `Input` leaf** (a memory load referenced by more
    /// than one use) — the multi-output path, so the shared `dy` load appears
    /// once. Single-output paths keep leaves inlined (a leaf ref is free).
    hoist_shared_leaves: bool,
    /// Per-node "extra use" count beyond the intra-DAG `consumers` edges — the
    /// multi-output root multiplicity (a node that is the output root of `k`
    /// bodies has `k` extra uses). Empty ⇒ all zero (single-output). Combined
    /// with `consumers` this is the node's total use count, which decides
    /// sharing.
    extra_uses: &'u [u32],
}

impl HoistPolicy<'_> {
    /// Total uses of `id` = intra-DAG consumer edges + multi-output root uses.
    fn total_uses(&self, dag: &ExprDag, id: NodeId) -> u32 {
        dag.consumers(id) + self.extra_uses.get(id as usize).copied().unwrap_or(0)
    }
}

/// Lower a **multi-root** DAG (one root per output body, from
/// [`ExprDag::from_exprs`]) to `(prelude, root_refs)` — the cross-body-CSE core
/// of the multi-output emitter. All roots are lowered against ONE shared `refs`
/// memo and ONE shared `prelude`, so a subexpression shared between outputs is
/// emitted once and referenced by each store. Beyond the intra-body sharing
/// [`lower_dag`] already hoists, this additionally hoists:
///
/// - a value used by more than one output body (a shared interior, or a node
///   that is one body's root and another body's interior), via the
///   root-multiplicity `extra_uses`;
/// - a **shared `Input` leaf** — the shared `dy` load — so it appears in the
///   source exactly once (the "strictly fewer global loads" win).
///
/// `hoist_all` mirrors [`lower_dag_all`] for the packed pair-split path (every
/// non-leaf a `tmp`). `root_refs[j]` names output body `j`'s value; a node that
/// is the sole use of its value inlines exactly as the single-output path does.
pub fn lower_dag_multi(
    dag: &ExprDag,
    ctype: &str,
    lo: &Lowering<'_>,
    hoist_all: bool,
) -> Result<(Vec<String>, Vec<String>), LowerError> {
    // Root multiplicity: how many output bodies name each node as their root.
    // A node that is a body root AND referenced by another node (or the root of
    // two bodies) has total_uses > 1, so it hoists once rather than re-emitting.
    let mut extra_uses = vec![0u32; dag.len()];
    for &r in dag.roots() {
        extra_uses[r as usize] += 1;
    }
    let policy = HoistPolicy {
        hoist_all,
        hoist_shared_leaves: true,
        extra_uses: &extra_uses,
    };
    let mut refs: Vec<Option<String>> = vec![None; dag.len()];
    let mut prelude: Vec<String> = Vec::new();
    // One at a time rather than `collect()`: a decline is a SUCCESS value, so
    // collecting would hand back a Vec containing one and a caller could emit it.
    // The first decline aborts the whole multi-body lowering, which is the only
    // correct answer -- a kernel with one unspellable output is not a kernel with
    // n-1 outputs.
    let mut root_refs = Vec::with_capacity(dag.roots().len());
    for &r in dag.roots() {
        let one = lower_node(dag, r, ctype, lo, &mut refs, &mut prelude, &policy)?
            .spelled()
            .map_err(LowerError::from)?;
        root_refs.push(one);
    }
    Ok((prelude, root_refs))
}

/// [`lower_dag`], but hoisting **every** non-leaf node to a named `tmp` (not
/// just shared ones). For lowerings whose op spellings reference an operand
/// string more than once (e.g. the packed f16/bf16 pair-scalarization, which
/// splits one operand into `__low2half(x)` / `__high2half(x)`), inlining would
/// duplicate whole subexpression *text* per reference — exponential in depth.
/// Hoist-all makes every operand a `tmp` name, so a duplicate is a name, never
/// an expression, and the emitted source stays linear. Values are unchanged.
///
/// # Errors
///
/// As [`lower_dag`]: a genuine seam failure propagates; a decline surfaces as
/// `Ok(Spelling::Declined(..))`.
pub fn lower_dag_all(
    dag: &ExprDag,
    ctype: &str,
    lo: &Lowering<'_>,
) -> Result<(Vec<String>, String), LowerError> {
    let mut refs: Vec<Option<String>> = vec![None; dag.len()];
    let mut prelude: Vec<String> = Vec::new();
    let policy = HoistPolicy {
        hoist_all: true,
        hoist_shared_leaves: false,
        extra_uses: &[],
    };
    // A decline becomes a LowerError HERE and not at the seam. That is the whole
    // boundary: at a seam, "I do not spell that" is an answer and must not be
    // `?`-able into a failure. At the top of a lowering it is terminal -- the body
    // cannot be emitted -- and LowerError's Unsupported* variants ARE the emitter's
    // typed-decline vocabulary (KISS-EMIT 6.8-0002). So the conversion happens once,
    // in one place, rather than each backend inventing it.
    let root = lower_node(dag, dag.root(), ctype, lo, &mut refs, &mut prelude, &policy)?
        .spelled()
        .map_err(LowerError::from)?;
    Ok((prelude, root))
}

/// Post-order, memoized lowering of one DAG node. Emits a shared interior once
/// (into `prelude`) and returns the string every use site references (a `tmpN`
/// name for a hoisted node, the inlined expression otherwise).
fn lower_node(
    dag: &ExprDag,
    id: NodeId,
    ctype: &str,
    lo: &Lowering<'_>,
    refs: &mut Vec<Option<String>>,
    prelude: &mut Vec<String>,
    policy: &HoistPolicy<'_>,
) -> Result<Spelling, LowerError> {
    if let Some(r) = &refs[id as usize] {
        return Ok(Spelling::Spelled(r.clone()));
    }
    // Copy the node out (all fields are `Copy`) so the immutable borrow of `dag`
    // is released before the `&mut refs`/`&mut prelude` recursion.
    let node = dag.node(id).clone();
    macro_rules! child {
        ($n:expr) => {
            spelled_or_return_decline!(lower_node(dag, $n, ctype, lo, refs, prelude, policy))
        };
    }
    let mut native = None;
    if matches!(
        node,
        DagNode::Pack(_)
            | DagNode::Extract(..)
            | DagNode::Add(..)
            | DagNode::Sub(..)
            | DagNode::Mul(..)
            | DagNode::Binary(..)
            | DagNode::Fma(..)
            | DagNode::Select(..)
            | DagNode::Cast(..)
            | DagNode::BitcastPacked(..)
    ) && lo.compute.is_some()
    {
        let kids = crate::ir::node_children(&node);
        // A declined native `Extract` falls back to the scalar lane, so what lowering its
        // operand declared is taken back.
        let before = matches!(node, DagNode::Extract(..)).then(|| (refs.clone(), prelude.len()));
        let done = packed_node(&dag.node_expr(id), lo, &mut |n, _| {
            lower_node(dag, kids[n], ctype, lo, refs, prelude, policy)
        });
        match done {
            Some(Ok(Spelling::Spelled(s))) => native = Some(s),
            Some(other) => return other,
            None => {
                if let Some((old_refs, len)) = before {
                    *refs = old_refs;
                    prelude.truncate(len);
                }
            }
        }
    }
    let int_form = match int_node_of_dag(dag, &node, lo) {
        _ if native.is_some() => None,
        Some(Err(why)) => return Ok(mixed_int_decline(why)),
        Some(Ok(f)) => Some(f),
        None => None,
    };
    let int_form_type = int_form
        .as_ref()
        .and_then(|(op, t, _)| (!matches!(op, IntOp::Cmp(_))).then_some(*t));
    let rhs = match node {
        _ if native.is_some() => native.expect("checked by the guard"),
        _ if int_form.is_some() => {
            let (op, t, kids) = int_form.expect("checked by the guard");
            let mut operands = Vec::with_capacity(kids.len());
            for k in kids {
                operands.push(child!(k));
            }
            spelled_or_return_decline!((lo.int_op)(op, t, operands))
        }
        DagNode::CoordInt(d, t) => spelled_or_return_decline!((lo.coord_int)(d, t)),
        DagNode::ConstInt(v, t) => spelled_or_return_decline!((lo.const_int)(v, t)),
        DagNode::Input(i) => spelled_or_return_decline!((lo.leaf)(i)),
        DagNode::Reduced(i) => spelled_or_return_decline!((lo.reduced)(i)),
        DagNode::Coord(d) => spelled_or_return_decline!((lo.coord)(d)),
        DagNode::Param(i) => format!("p{i}"),
        DagNode::Const(v) => spelled_or_return_decline!((lo.constant)(v)),
        DagNode::Unary(op, x) => {
            let x = child!(x);
            spelled_or_return_decline!((lo.unary)(op, x))
        }
        DagNode::Binary(op, a, b) => {
            let (a, b) = (child!(a), child!(b));
            spelled_or_return_decline!((lo.binary)(op, a, b))
        }
        DagNode::Select(c, a, b) => {
            let (c, a, b) = (child!(c), child!(a), child!(b));
            spelled_or_return_decline!((lo.select)(c, a, b))
        }
        DagNode::Fma(a, b, c) => {
            let (a, b, c) = (child!(a), child!(b), child!(c));
            spelled_or_return_decline!((lo.fma)(a, b, c))
        }
        DagNode::IntOp3(..) => return Ok(int_op3_decline()),
        DagNode::Cast(x, spec) => {
            let from = match typed_source(&dag.node_expr(x), lo, DeclinedOp::Cast) {
                Ok(t) => t,
                Err(declined) => return Ok(declined),
            };
            let x = child!(x);
            spelled_or_return_decline!((lo.cast)(x, from, spec))
        }
        DagNode::Bitcast(x, to) => {
            let from = match typed_source(&dag.node_expr(x), lo, DeclinedOp::Bitcast) {
                Ok(t) => t,
                Err(declined) => return Ok(declined),
            };
            let x = child!(x);
            spelled_or_return_decline!((lo.bitcast)(x, from, to))
        }
        // The wrapped operation's node is never lowered itself: its OPERANDS are,
        // and the qualified spelling replaces the whole operation.
        DagNode::Extract(..) => match scalar_lane(&dag.node_expr(id), lo) {
            Some(lane) => spelled_or_return_decline!(lower_expr(&lane, lo)),
            None => return Ok(packed_decline()),
        },
        DagNode::Pack(_) | DagNode::BitcastPacked(..) => return Ok(packed_decline()),
        DagNode::Aggregate(_) | DagNode::Field(..) => {
            panic!("an aggregate is resolved out of a kernel before lowering")
        }
        DagNode::Local(i) => return (lo.local)(i),
        DagNode::Exec(id) => return (lo.exec)(id),
        DagNode::Qualified(x, n) => {
            let Some((op, kids)) = QualOp::of_node(dag.node(x)) else {
                return Ok(qualified_child_decline(n));
            };
            if n.max_ulp.is_some() && !op.meets_stated_ulp(n) {
                return Ok(stated_ulp_decline(op, n));
            }
            let mut operands = Vec::with_capacity(kids.len());
            for k in kids {
                operands.push(child!(k));
            }
            spelled_or_return_decline!((lo.qualified)(op, operands, n))
        }
        DagNode::Add(a, b) => {
            let (a, b) = (child!(a), child!(b));
            spelled_or_return_decline!((lo.arith)(ArithOp::Add, a, b))
        }
        DagNode::Sub(a, b) => {
            let (a, b) = (child!(a), child!(b));
            spelled_or_return_decline!((lo.arith)(ArithOp::Sub, a, b))
        }
        DagNode::Mul(a, b) => {
            let (a, b) = (child!(a), child!(b));
            spelled_or_return_decline!((lo.arith)(ArithOp::Mul, a, b))
        }
        DagNode::Div(a, b) => {
            let (a, b) = (child!(a), child!(b));
            spelled_or_return_decline!((lo.arith)(ArithOp::Div, a, b))
        }
    };
    // Hoisting decision:
    // - a non-leaf hoists when `hoist_all` (packed pair-split), or when it is
    //   shared — total uses > 1 (intra-body consumer edges + multi-output root
    //   multiplicity). A single-use root has total_uses <= 1, so it inlines
    //   into its store, byte-identical to `lower_expr`.
    // - a leaf normally inlines (a leaf ref is free); under `hoist_shared_leaves`
    //   (multi-output) a shared `Input` LEAF — a memory load referenced by more
    //   than one output — hoists so the load appears once. Const/Param/Coord/
    //   Reduced leaves stay inlined (no load to dedup; multi-output bodies carry
    //   no Coord/Reduced anyway).
    let shared = policy.total_uses(dag, id) > 1;
    let hoist = if node.is_leaf() {
        policy.hoist_shared_leaves && matches!(node, DagNode::Input(_)) && shared
    } else {
        policy.hoist_all || shared
    };
    // A packed value's temporary is of its vector type; with no name for it, it is inlined.
    let packed = match lo.compute {
        Some(c) if hoist => match crate::types::infer_ty_in(&dag.node_expr(id), c, lo.locals) {
            Ok(crate::types::Ty::Packed(elem, lanes)) => Some((lo.vector_type)(elem, lanes)),
            _ => None,
        },
        _ => None,
    };
    let hoist = hoist && !matches!(packed, Some(None));
    let r = if hoist {
        let name = format!("tmp{}", prelude.len());
        // A Cast/Bitcast result is NOT the compute type, so its temporary needs its
        // own declaration type; an emitter that cannot name it declines.
        let temp_type = match node {
            _ if packed.is_some() => packed.flatten(),
            DagNode::Cast(_, spec) => (lo.type_name)(spec.to),
            DagNode::Bitcast(_, to) => (lo.type_name)(to),
            // A lane has its own element type, which may not be the compute type.
            DagNode::Extract(..) => {
                match lo.compute.map(|c| (c, infer_lo(&dag.node_expr(id), c, lo))) {
                    Some((c, Ok(t))) if t != c => (lo.type_name)(t),
                    _ => Some(ctype.to_string()),
                }
            }
            // An integer-typed operation's temporary is of its integer type (a
            // comparison's result is the compute type, so it falls through).
            _ => match int_form_type {
                Some(t) => (lo.type_name)(t),
                None => Some(ctype.to_string()),
            },
        };
        let Some(temp_type) = temp_type else {
            return Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Cast,
                why: "a shared Cast/Bitcast needs a temporary of a non-compute type but the \
                      emitter supplies no `type_name` seam for it"
                    .to_string(),
            }));
        };
        prelude.push((lo.temp)(&temp_type, &name, &rhs));
        name
    } else {
        rhs
    };
    refs[id as usize] = Some(r.clone());
    Ok(Spelling::Spelled(r))
}

/// Every backend gates the plan by its `total_integer_ops` (`plan::try_build_plan_for`).
impl<B: Backend + ?Sized> crate::plan::IntegerOpsGate for B {
    fn declares_total_integer_ops(&self) -> bool {
        self.total_integer_ops()
    }
    fn declares_strided_row_reduce(&self) -> bool {
        self.strided_row_reduce()
    }
    fn declares_strided_scan(&self) -> bool {
        self.strided_scan()
    }
    fn declares_output_views(&self) -> bool {
        self.output_views()
    }
}
