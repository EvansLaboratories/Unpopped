// SPDX-License-Identifier: MIT OR Apache-2.0
//! The op **algorithm** IR — a small, backend-agnostic tensor expression.
//!
//! An op is the *pure function* computed at each output coordinate ([`OpDef`]),
//! described as a scalar-op DAG ([`ScalarExpr`]) over its input operands plus an
//! access pattern ([`Access`]). The emitter lowers this to a concrete backend
//! and *schedule* (chosen per [`unpopped_vocab::StructureKey`] cell).
//! Describing the math here — rather than as opaque CUDA — is what lets the
//! emitter vectorize, hoist, and fuse, because it can see the dataflow.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use unpopped_vocab::{AxisMask, ElementKind};

/// The four **infix arithmetic** nodes, named so a backend can spell them as
/// something other than a C operator.
///
/// `Add`/`Sub`/`Mul`/`Div` are `ScalarExpr` variants rather than [`BinaryOp`]
/// members, so until now they had no seam: `lower_expr` hardcoded `(a + b)`.
/// That is correct for every scalar dtype and impossible for one whose C type is
/// a **struct** — MSVC does not implement C99 `_Complex` at all (it ships
/// `_Fcomplex` with `_FCbuild`/`_FCmulcc` library calls instead), so a portable
/// complex lowering cannot use operators on any compiler and must call functions.
///
/// This enum is what lets a backend answer that without every other backend
/// changing.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ArithOp {
    /// `a + b`
    Add,
    /// `a - b`
    Sub,
    /// `a * b`
    Mul,
    /// `a / b`
    Div,
}

impl ArithOp {
    /// The C infix operator this arithmetic spells by default.
    #[must_use]
    pub const fn c_operator(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
        }
    }
}

/// Rounding direction of a lossy [`ScalarExpr::Cast`] (IEEE 754 names).
///
/// Consulted only when the conversion cannot be exact (wider float to narrower
/// float, float to integer, integer to float). Stochastic rounding needs a
/// random-bits operand and is a separate follow-up, hence `non_exhaustive`.
///
/// A [`ScalarExpr::Qualified`] arithmetic operation takes only the four IEEE directions
/// (PTX `add.rn/.rz/.rm/.rp`); [`Self::NearestAway`] there is a type error.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RoundMode {
    /// Round to nearest, ties to even (`.rn`).
    NearestEven,
    /// Round toward zero (`.rz`).
    TowardZero,
    /// Round toward negative infinity (`.rm`).
    TowardNegInf,
    /// Round toward positive infinity (`.rp`).
    TowardPosInf,
    /// Round to nearest, ties away from zero (PTX `.rna`, C `round`). Only a [`ScalarExpr::Cast`] takes it.
    NearestAway,
}

/// Out-of-range behaviour of a [`ScalarExpr::Cast`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Saturation {
    /// Integer narrowing wraps (two's-complement truncation); float narrowing
    /// overflows to infinity per the rounding mode.
    Wrap,
    /// Clamp into the destination's range. Required for float to integer (which
    /// also maps NaN to 0, so no emitter reaches C's undefined behaviour).
    Clamp,
    /// Float narrowing clamps to the largest finite value instead of overflowing
    /// to infinity (PTX `.satfinite`); NaN stays NaN.
    ClampFinite,
}

/// The conversion a [`ScalarExpr::Cast`] performs: destination type plus how to round
/// and saturate.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CastSpec {
    /// Destination type of the conversion.
    #[serde(with = "crate::text::ek")]
    pub to: ElementKind,
    /// Rounding direction when the value is not exactly representable.
    pub round: RoundMode,
    /// Out-of-range behaviour.
    pub sat: Saturation,
}

/// How one arithmetic operation rounds and flushes (`docs/ir-numerics-qualifiers.md`).
///
/// Carried by [`ScalarExpr::Qualified`]. `Default` is the unqualified behaviour
/// (round to nearest even, denormals honoured, the exact function).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Numerics {
    /// IEEE 754 rounding attribute of the single operation.
    pub round: RoundMode,
    /// Flush subnormal operands and a subnormal result to a same-signed zero (PTX `.ftz`).
    pub ftz: bool,
    /// Licence to use an approximate form within the bound of
    /// [`crate::numerics::approx_within`]; a backend may still spell the exact function.
    pub approx: bool,
    /// The CUDA fast-math intrinsic this approximate node was lifted from (ROADMAP U37), when it was one: a hint, never a
    /// meaning (the oracle and every checker rule except the one below ignore it, and the node computes the same with or without
    /// it). Only an `approx` node of the operation the intrinsic lowers to may carry one ([`ApproxSpelling::op`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spelling: Option<ApproxSpelling>,
    /// The accuracy the source states for this node's result, in whole ULPs from the exact value (ROADMAP U91); `None` states
    /// none. It is stored, never combined: [`crate::contract::ulp_bound`] reports a body holding one as unknown. The oracle
    /// computes the same with or without it. Lowering meets it only for the correctly rounded operations
    /// ([`QualOp::meets_stated_ulp`]) and declines it on every other node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ulp: Option<core::num::NonZeroU32>,
}

impl Default for Numerics {
    fn default() -> Self {
        Numerics {
            round: RoundMode::NearestEven,
            ftz: false,
            approx: false,
            spelling: None,
            max_ulp: None,
        }
    }
}

/// The CUDA fast-math intrinsic a lifted approximate node came from (ROADMAP U37, `docs/idiom-lifting-design.md` section 4.3).
///
/// The walker lifts `__expf(x)` to `ex2.approx(x * log2 e)` (a `Qualified(Exp2, approx)` over `x * log2 e`), so the token
/// `__expf` is gone from the IR; this names it. A re-emit for a CUDA target that finds the node's operand and any surrounding scale
/// exactly as the walker built them may print the token; in every other case (a hand-built node, an edited operand, another
/// target) it prints the exact function or the `ex2.approx` sequence, never the token.
/// `__powf` lifts as two approximate nodes and records no spelling.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ApproxSpelling {
    /// `__expf`: `Exp2` over `x * log2 e`.
    Expf,
    /// `__exp10f`: `Exp2` over `x * log2 10`.
    Exp10f,
    /// `__log2f`: `Log2`.
    Log2f,
    /// `__logf`: `Log2`, scaled by `ln 2` outside the node.
    Logf,
    /// `__log10f`: `Log2`, scaled by `log10 2` outside the node.
    Log10f,
    /// `__fdividef`: `Div`.
    Fdividef,
    /// `__cosf`: `Cos`.
    Cosf,
    /// `__sinf`: `Sin`.
    Sinf,
    /// `__tanf`: `Tan`.
    Tanf,
}

impl ApproxSpelling {
    /// The CUDA token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Expf => "__expf",
            Self::Exp10f => "__exp10f",
            Self::Log2f => "__log2f",
            Self::Logf => "__logf",
            Self::Log10f => "__log10f",
            Self::Fdividef => "__fdividef",
            Self::Cosf => "__cosf",
            Self::Sinf => "__sinf",
            Self::Tanf => "__tanf",
        }
    }

    /// The operation the qualified node wraps.
    #[must_use]
    pub fn op(self) -> QualOp {
        match self {
            Self::Expf | Self::Exp10f => QualOp::Exp2,
            Self::Log2f | Self::Logf | Self::Log10f => QualOp::Log2,
            Self::Fdividef => QualOp::Div,
            Self::Cosf => QualOp::Cos,
            Self::Sinf => QualOp::Sin,
            Self::Tanf => QualOp::Tan,
        }
    }
}

/// The operations a [`ScalarExpr::Qualified`] node may wrap.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QualOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`.
    Div,
    /// `a * b + c`, one rounding ([`ScalarExpr::Fma`]).
    Fma,
    /// Square root.
    Sqrt,
    /// Reciprocal square root.
    Rsqrt,
    /// Reciprocal.
    Recip,
    /// Base-2 exponential.
    Exp2,
    /// Base-2 logarithm.
    Log2,
    /// Cosine (radians). Marked `approx`, its bound is absolute and holds on `[-pi, pi]` only
    /// ([`crate::numerics::COS_APPROX_ABS`]: the CUDA Programming Guide lists 2^-21.41 (v13.5) and 2^-21.19 (v10.2 and
    /// earlier); the larger is used).
    Cos,
    /// Sine (radians). Marked `approx`, its ulp bound is unknown; the reference check applies an absolute tolerance on
    /// `[-pi, pi]` only ([`crate::numerics::SIN_APPROX_ABS`]).
    Sin,
    /// Tangent (radians). Marked `approx`, its ulp bound is unknown; the reference check applies an absolute tolerance on
    /// `[-pi/4, pi/4]` only ([`crate::numerics::TAN_APPROX_ABS`]).
    Tan,
}

impl QualOp {
    /// Number of operands.
    #[must_use]
    pub fn arity(self) -> usize {
        match self {
            QualOp::Add | QualOp::Sub | QualOp::Mul | QualOp::Div => 2,
            QualOp::Fma => 3,
            _ => 1,
        }
    }

    /// May the operation take a rounding mode other than nearest-even?
    #[must_use]
    pub fn takes_directed_round(self) -> bool {
        matches!(
            self,
            QualOp::Add | QualOp::Sub | QualOp::Mul | QualOp::Div | QualOp::Fma | QualOp::Sqrt
        )
    }

    /// May the operation be marked `approx`?
    #[must_use]
    pub fn takes_approx(self) -> bool {
        matches!(
            self,
            QualOp::Div
                | QualOp::Sqrt
                | QualOp::Rsqrt
                | QualOp::Recip
                | QualOp::Exp2
                | QualOp::Log2
                | QualOp::Cos
                | QualOp::Sin
                | QualOp::Tan
        )
    }

    /// May the operation be marked `approx` on `f64` operands (ROADMAP U43b)? The ones with an ulp bound: not `Cos`, `Sin` or
    /// `Tan`, whose absolute bounds are `f32` figures.
    #[must_use]
    pub fn takes_f64_approx(self) -> bool {
        self.takes_approx() && !matches!(self, QualOp::Cos | QualOp::Sin | QualOp::Tan)
    }

    /// Whether this operation under `n` is within any stated [`Numerics::max_ulp`] by its own definition: `a + b`, `a - b`,
    /// `a * b`, `a / b`, `fma` and the square root are correctly rounded (under one ULP in every rounding mode) unless `approx`
    /// licenses an approximate form.
    #[must_use]
    pub fn meets_stated_ulp(self, n: Numerics) -> bool {
        !n.approx
            && matches!(
                self,
                Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Fma | Self::Sqrt
            )
    }

    /// The operation and its operands if `e` is one a `Qualified` node may wrap.
    #[must_use]
    pub fn of(e: &ScalarExpr) -> Option<(QualOp, Vec<&ScalarExpr>)> {
        Some(match e {
            ScalarExpr::Add(a, b) => (QualOp::Add, vec![a, b]),
            ScalarExpr::Sub(a, b) => (QualOp::Sub, vec![a, b]),
            ScalarExpr::Mul(a, b) => (QualOp::Mul, vec![a, b]),
            ScalarExpr::Div(a, b) => (QualOp::Div, vec![a, b]),
            ScalarExpr::Fma(a, b, c) => (QualOp::Fma, vec![a, b, c]),
            ScalarExpr::Unary(UnaryOp::Sqrt, x) => (QualOp::Sqrt, vec![x]),
            ScalarExpr::Unary(UnaryOp::Rsqrt, x) => (QualOp::Rsqrt, vec![x]),
            ScalarExpr::Unary(UnaryOp::Recip, x) => (QualOp::Recip, vec![x]),
            ScalarExpr::Unary(UnaryOp::Exp2, x) => (QualOp::Exp2, vec![x]),
            ScalarExpr::Unary(UnaryOp::Log2, x) => (QualOp::Log2, vec![x]),
            ScalarExpr::Unary(UnaryOp::Cos, x) => (QualOp::Cos, vec![x]),
            ScalarExpr::Unary(UnaryOp::Sin, x) => (QualOp::Sin, vec![x]),
            ScalarExpr::Unary(UnaryOp::Tan, x) => (QualOp::Tan, vec![x]),
            _ => return None,
        })
    }

    /// As [`QualOp::of`], over a DAG node (operands are node ids).
    #[must_use]
    pub fn of_node(n: &DagNode) -> Option<(QualOp, Vec<NodeId>)> {
        Some(match *n {
            DagNode::Add(a, b) => (QualOp::Add, vec![a, b]),
            DagNode::Sub(a, b) => (QualOp::Sub, vec![a, b]),
            DagNode::Mul(a, b) => (QualOp::Mul, vec![a, b]),
            DagNode::Div(a, b) => (QualOp::Div, vec![a, b]),
            DagNode::Fma(a, b, c) => (QualOp::Fma, vec![a, b, c]),
            DagNode::Unary(UnaryOp::Sqrt, x) => (QualOp::Sqrt, vec![x]),
            DagNode::Unary(UnaryOp::Rsqrt, x) => (QualOp::Rsqrt, vec![x]),
            DagNode::Unary(UnaryOp::Recip, x) => (QualOp::Recip, vec![x]),
            DagNode::Unary(UnaryOp::Exp2, x) => (QualOp::Exp2, vec![x]),
            DagNode::Unary(UnaryOp::Log2, x) => (QualOp::Log2, vec![x]),
            DagNode::Unary(UnaryOp::Cos, x) => (QualOp::Cos, vec![x]),
            DagNode::Unary(UnaryOp::Sin, x) => (QualOp::Sin, vec![x]),
            DagNode::Unary(UnaryOp::Tan, x) => (QualOp::Tan, vec![x]),
            _ => return None,
        })
    }
}

/// A scalar compute expression — the per-output-coordinate math, as a typed DAG.
///
/// Backend-agnostic: every emitter lowers it by walking the tree with per-backend
/// accessors for the leaves (see [`crate::backend::Lowering`]).
// ScalarExpr is intentionally NOT `#[non_exhaustive]`, the `EpilogueKind` rationale,
// and it is the strongest case in the crate: ~740 sites match it, and an emitter or
// oracle arm that silently ignored a new expression node would emit WRONG MATH with
// no error. A new node MUST break every lowering, every oracle arm and every
// optimizer rule at compile time so each one chooses to handle or reject it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ScalarExpr {
    /// The value of input operand `i` at the current coordinate.
    Input(u8),
    /// A compile-time scalar constant — the same value at every coordinate.
    #[serde(with = "crate::text::f64_repr")]
    Const(f64),
    /// A runtime scalar parameter — the op's `p{i}` launch argument. Distinct
    /// from [`ScalarExpr::Const`]: a `Const` is folded into the kernel, a
    /// `Param` is passed at launch (and, in a fused graph, comes from an
    /// `AddScalar`/`MulScalar` attribute via the pattern's `extract:`).
    Param(u8),
    /// The reduced scalar produced by a fold stage, broadcast to the per-element
    /// math. A leaf exactly like [`ScalarExpr::Input`]/`Param` — to the epilogue a
    /// fold result is just another scalar source.
    ///
    /// ⚠️ **NOT RowReduce-only.** It is the shared bridge for **every**
    /// fold-shaped access: `Scan`'s `post` reaches the running prefix through it
    /// (identity `Reduced(0)`), and `Reduction`/`Window` epilogues do the same.
    /// This doc said *"legal only inside a `RowReduce`"* until 2026-09-05 — true
    /// when written, when `RowReduce` was the only user, and narrower than the
    /// truth once `Scan` and `Window` arrived. **Found while answering a KISS
    /// consensus question about which §6.12 leaf `scan_placeholder` corresponds
    /// to: the stale doc would have made the answer "RowReduce only", which is
    /// wrong.**
    ///
    /// Legal in a stage `pre` referencing an EARLIER stage (`Reduced(j)`, `j < i`)
    /// and in the epilogue/`post` (any `Reduced(0..n_stages)`). Rejected in a
    /// scan's `pre`, where no running result exists yet.
    ///
    /// ⚠️ **Carries a STAGE INDEX AND NOTHING ELSE.** There is no carry-vs-element
    /// role here or anywhere in this IR. Never an `Input` — it carries no bind
    /// index and must not be folded across rows by the optimizer.
    Reduced(u8),
    /// The **output element's coordinate** along axis `axis` (increment 0d) —
    /// the row-major unravel of the output index over the cell's iteration
    /// shape, converted to the compute dtype. `Coord(1)` at output element
    /// `[i, j]` of a rank-2 op is the value `j` as a `float`/`double`.
    ///
    /// A leaf exactly like [`ScalarExpr::Reduced`]: opaque to the optimizer
    /// (hash/intern by `axis`, never an `Input`, never const-folded — its
    /// value varies per coordinate), lowered by the backend's coordinate
    /// accessor. Legality (enforced at the top of `plan::build_plan`, every
    /// `Access` arm, with independent emitter backstops in `cuda`):
    ///
    /// - **dtype**: `F32`/`F32Strict`/`F64` ONLY. f16/bf16 reject — their max
    ///   exactly-representable integer is 2048 (bf16: 256), which real axis
    ///   extents exceed, so a half coordinate would silently round. Int
    ///   dtypes reject — the coordinate is spelled as a float cast
    ///   (`(float)c{d}`), the same double-math hazard as `Const`/`Param` at
    ///   int dtypes; an int-literal coordinate spelling is the queued
    ///   follow-up.
    /// - **exactness bound (documented honestly)**: an f32 coordinate is
    ///   exact only while the axis extent ≤ 2²⁴ (f64: 2⁵³). The per-axis
    ///   "extent fits the compute dtype's exact-integer range" check is a
    ///   **caller precondition**: the structure key deliberately abstracts
    ///   numeric extents away — the same trust level as the established
    ///   RowReduce column-weight extent precondition (see
    ///   `plan::check_row_reduce`'s caller-pre-condition note).
    /// - **access**: [`Access::Elementwise`] bodies ONLY (v1). Reduction-class
    ///   bodies reject: a coordinate along a reduced/folded axis is ambiguous
    ///   (which fold iteration?), and RowReduce/Contraction epilogues iterate
    ///   their own coordinate spaces (row/column, m/n) — lifting Coord into
    ///   them needs explicit per-arm semantics, deferred.
    /// - **axis**: must be `< key.rank` (validated at plan time).
    /// - **schedule**: a Coord body always lowers via `Schedule::Strided` —
    ///   the one emitter that materializes the per-axis coordinates `c{d}`;
    ///   never `Vectorized`/`Scalar` (a linear-index kernel has no per-axis
    ///   coordinates to read).
    Coord(u8),
    /// The output element's coordinate along `axis` as an **exact integer** of type
    /// `.1` (`docs/ir-typed-expressions.md` section 8): no float round-trip, so no
    /// 2^24 exactness bound. `.1` is one of `I32`, `I64`, `U32`. Legality is
    /// [`ScalarExpr::Coord`]'s (Elementwise, `axis < rank`, `Schedule::Strided`).
    /// A leaf, opaque to the optimizer.
    CoordInt(u8, #[serde(with = "crate::text::ek")] ElementKind),
    /// A compile-time **integer** constant of type `.1` (`I32`, `I64`, `U32` or `U64`),
    /// exact (never a float), which `Const` cannot be at an integer type without the
    /// double-math hazard. The value must be in the type's range.
    ConstInt(i128, #[serde(with = "crate::text::ek")] ElementKind),
    /// A read of kernel-layer local `.0` (`docs/ir-kernel-layer.md` section 3). A leaf that has
    /// meaning only inside a `crate::kernel::KernelFn`; its type comes from that function's
    /// local declarations, so [`crate::types::infer`] refuses it (`TypeError::LocalOutsideKernel`)
    /// and the plan gate declines any `OpDef` body that contains one.
    Local(u32),
    /// An execution id of the launch (`docs/u3-row4-scopes-and-memory-spaces.md` section 2): type
    /// `U32`. A leaf with meaning only inside a `crate::kernel::KernelFn` that has a launch shape;
    /// opaque to the optimizer, refused by [`crate::types::infer`] and the plan gate like `Local`.
    Exec(crate::exec::ExecId),
    /// A **packed value** of 2 or 4 scalar lanes (`half2`/`float4`-style), lane `i` being
    /// child `i` (`docs/ir-typed-expressions.md` section 9). Children share one scalar type;
    /// a lane is never itself packed. Only [`ScalarExpr::Extract`] consumes it in this
    /// increment, so a packed value is always reducible to scalars.
    Pack(Vec<ScalarExpr>),
    /// Lane `.1` of the packed value `.0`; its type is the lane type.
    Extract(Box<ScalarExpr>, u8),
    /// An **aggregate value** (ROADMAP U52, shape A1): a struct, optional or enum, one child per field, in field order. A field
    /// may be an aggregate itself. It has no type of its own: only [`ScalarExpr::Field`] consumes it, directly or through a
    /// [`ScalarExpr::Select`] of two aggregates, and [`crate::kernel::KernelFn::resolve_aggregates`] rewrites that away.
    Aggregate(Vec<ScalarExpr>),
    /// Field `.1` of the aggregate `.0`. Only the named field is part of the program: the other fields are neither typed
    /// nor evaluated.
    Field(Box<ScalarExpr>, u32),
    /// Reinterpret the bits of the scalar `.0` as a **packed value** of `.2` lanes of type
    /// `.1` (`docs/ir-typed-expressions.md` section 9): lane 0 is the least significant.
    /// The inverse of [`ScalarExpr::Bitcast`] over a packed operand; total lane bits must
    /// equal the operand's width.
    BitcastPacked(
        Box<ScalarExpr>,
        #[serde(with = "crate::text::ek")] ElementKind,
        u8,
    ),
    /// Sum of two sub-expressions.
    Add(Box<ScalarExpr>, Box<ScalarExpr>),
    /// Difference of two sub-expressions.
    Sub(Box<ScalarExpr>, Box<ScalarExpr>),
    /// Product of two sub-expressions.
    Mul(Box<ScalarExpr>, Box<ScalarExpr>),
    /// Quotient of two sub-expressions.
    Div(Box<ScalarExpr>, Box<ScalarExpr>),
    /// A unary math / activation op applied to a sub-expression.
    Unary(UnaryOp, Box<ScalarExpr>),
    /// A non-infix binary op (`max`/`min`/`pow`/`rem`/`atan2`/…) — a backend
    /// function call.
    Binary(BinaryOp, Box<ScalarExpr>, Box<ScalarExpr>),
    /// Bitwise ternary select: `out = if cond != 0 { a } else { b }` — the
    /// WHERE/SELECT increment, and the IR's first 3-child node.
    ///
    /// Operand order is `(cond, a, b)` — Fuel's `Where` order. `cond` is any
    /// expression in the compute dtype, tested `!= 0` at lowering
    /// (nonzero-true; `-0.0` is false — both zero signs are `!= 0`-false in
    /// every width; NaN is true — numpy truthiness. torch never sees a float
    /// cond: `torch.where` requires bool; Fuel never does either: its `Where`
    /// cond is a U8 tensor, IEEE-unordered handling lives upstream in the
    /// compare family).
    ///
    /// The chosen arm's bits move **UNTOUCHED**: no arithmetic, no conversion
    /// ever touches an arm — the C ternary with both arms typed in the
    /// compute dtype is data movement only (setp+selp), so the sign of zero
    /// and NaN payloads (quiet AND signaling) survive the pick. This is what
    /// distinguishes `select(cond, x, 0)` from the mask-multiply `x * cond`:
    /// the multiply stores `-0.0` for a masked negative and `NaN` for a
    /// masked NaN, and `x * 1.0` quiets a kept sNaN — the exact bespoke-triu
    /// bit gap the 0d on-device audit measured. The two forms are NEVER
    /// rewritten into each other (see `crate::optimize`).
    ///
    /// NOT commutative in any operand; never folded or rewritten (zero
    /// optimizer rules — `select_is_never_folded_or_rewritten` pins it).
    /// Legality (enforced at the top of `plan::build_plan` with independent
    /// emitter backstops in `cuda`): float compute dtypes only in v1
    /// (f32/f32s/f64/f16/bf16 — int select would raise the 0c U8/I8
    /// cond-observer question, rejected outright with zero bespoke-parity
    /// loss); legal in every `Access` arm at those dtypes (a select inside a
    /// Reduction pre-expr is the masked-sum shape). At f16/bf16 only the
    /// *cond* promotes to f32 (exact); arms are picked as raw half bits.
    Select(Box<ScalarExpr>, Box<ScalarExpr>, Box<ScalarExpr>),
    /// Fused multiply-add: `out = a * b + c` with a **single** rounding (IEEE 754
    /// `fusedMultiplyAdd`), operand order `(a, b, c)`. The product is never
    /// rounded on its own, so `Fma(a, b, c)` is *not* `Add(Mul(a, b), c)` and the
    /// two are never rewritten into each other (see `crate::optimize`).
    ///
    /// Legality (enforced at the top of `plan::build_plan`): `f32`/`f32s`/`f64`
    /// compute dtypes only. `f16`/`bf16` decline, because the only way to spell a
    /// half FMA here is to widen to `f32`, and rounding the `f32` sum to half is a
    /// second rounding, so the result would not be fused. Integer and complex
    /// dtypes decline (no single-rounding meaning).
    ///
    /// Added by increment I1 of the IR-as-full-union programme
    /// (`docs/ir-union-design.md` 3.12).
    Fma(Box<ScalarExpr>, Box<ScalarExpr>, Box<ScalarExpr>),
    /// A three-operand operation on 32-bit integers ([`IntOp3`]), operands `(a, b, c)` as PTX orders them. Every
    /// operand is `U32` or `I32` and the node is `U32`. Kernel bodies only: a plan body is refused.
    IntOp3(IntOp3, Box<ScalarExpr>, Box<ScalarExpr>, Box<ScalarExpr>),
    /// Convert the VALUE of the operand to another type, with explicit rounding and
    /// saturation ([`CastSpec`]). The node's type is `spec.to`; see
    /// `docs/ir-typed-expressions.md` for the typing rules and the legality table.
    ///
    /// Never folded or rewritten by the optimizer (zero rules): a conversion is
    /// lossy, so `Cast(Cast(x))` is not `Cast(x)` in general.
    Cast(Box<ScalarExpr>, CastSpec),
    /// Reinterpret the operand's bits as another type of the same bit width. Moves
    /// bits and computes nothing: NaN payloads and the sign of zero survive.
    Bitcast(
        Box<ScalarExpr>,
        #[serde(with = "crate::text::ek")] ElementKind,
    ),
    /// The wrapped operation evaluated under [`Numerics`]: a rounding mode, flush
    /// to zero, and/or an approximate form. The wrapped node must be one
    /// [`QualOp::of`] accepts (the plan gate enforces this and which qualifiers
    /// each operation takes). The node's type is the child's. A backend that
    /// cannot honour a qualifier DECLINES; it never lowers the bare operation.
    /// Never rewritten by the optimizer. See `docs/ir-numerics-qualifiers.md`.
    Qualified(Box<ScalarExpr>, Numerics),
    /// A call to a **pure** extern declaration used as a value (ROADMAP U11): `decl` indexes `Module::externs`, `ty` is
    /// its single result, which the checker holds to the declaration's. Valid only in a kernel of a module.
    ExternPure {
        /// Index into `Module::externs`.
        decl: u32,
        /// The declared result type.
        #[serde(with = "crate::text::ek")]
        ty: ElementKind,
        /// The operands, in the order of the declared parameters.
        args: Vec<ScalarExpr>,
    },
}

impl ScalarExpr {
    /// The lanes `0..lanes` of the packed value `vector` folded left to right by `combine` in one thread (union row
    /// Mojo 54, `reduce_add`, `reduce_max`, ...): `combine(combine(lane 0, lane 1), lane 2)` and so on. Built of
    /// [`Self::Extract`], so it adds no node and `vector` is written once per lane. `lanes` of 0 or 1 is lane 0.
    #[must_use]
    pub fn fold_lanes(
        vector: &ScalarExpr,
        lanes: u8,
        combine: impl Fn(ScalarExpr, ScalarExpr) -> ScalarExpr,
    ) -> ScalarExpr {
        let lane = |i| ScalarExpr::Extract(Box::new(vector.clone()), i);
        (1..lanes).fold(lane(0), |acc, i| combine(acc, lane(i)))
    }
}

/// The operation of a [`ScalarExpr::IntOp3`], as PTX ISA 9.5 defines it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntOp3 {
    /// `lop3.b32`: any bitwise function of `a`, `b` and `c`. Bit `i` of the result is the bit of `lut` at the index
    /// `(a_i << 2) | (b_i << 1) | c_i`, so `lut` is the function applied to `0xF0`, `0xCC` and `0xAA`.
    Lop3(u8),
    /// `prmt.b32`: four bytes picked from the eight of `{b, a}` (byte 0 is the low byte of `a`), as `c` says under
    /// the mode.
    Prmt(PrmtMode),
    /// `shf.{l,r}.{clamp,wrap}.b32`: shift the 64-bit value with `b` above `a` by `c`, and keep the high word for a
    /// left shift or the low word for a right one. `clamp` limits `c` to 32; otherwise `c` is taken modulo 32.
    FunnelShift {
        /// Shift left (the high word is the result), or right (the low word).
        left: bool,
        /// `.clamp` rather than `.wrap`.
        clamp: bool,
    },
    /// `cvt.pack.sat`: the signed 32-bit `a` and `b`, each saturated to `bits` bits (2, 4, 8 or 16), in the low
    /// `2 * bits` bits (`b` lowest); the bits above are the low bits of `c`. At 16 bits `c` has no bit left and an
    /// emitter leaves it out.
    PackSat {
        /// Saturate to the signed range rather than the unsigned one.
        signed: bool,
        /// The width of each packed value.
        bits: u8,
    },
    /// `dp4a.atype.btype`: `c` plus the four products of the corresponding bytes of `a` and `b` (byte 0 the lowest), each
    /// byte sign- or zero-extended as its flag says, the sum wrapping at 32 bits.
    Dp4a {
        /// The bytes of `a` are signed.
        a_signed: bool,
        /// The bytes of `b` are signed.
        b_signed: bool,
    },
    /// `bfe.{u32,s32}`: the `c & 0xff` bits of `a` from bit `b & 0xff` up, extended to 32 bits. The fill is zero, or for
    /// `signed` the field's top bit (bit 31 of `a` where the field runs past it); a length of 0 gives 0.
    Bfe {
        /// Sign-extend the field.
        signed: bool,
    },
    /// `bfi.b32`: `b` with a low field of `a` inserted. Both of PTX's last operands are in `c`: the start bit in bits 0..8
    /// and the length in bits 8..16, the bits above ignored. Bits past bit 31 are dropped, and a length of 0 gives `b`.
    Bfi,
    /// `mad.hi.{u32,s32}` without `.sat`: the high word of the 64-bit product `a * b`, plus `c`, wrapping. `c = 0` is
    /// `mul.hi`.
    MadHi {
        /// The factors are signed.
        signed: bool,
    },
    /// A fused three-operand maximum or minimum (CUDA's DPX intrinsics, `__vimax3_s32` to `__viaddmin_s16x2_relu`),
    /// integers only. An emitter for a target without the instruction writes the same operations one at a time.
    Dpx(DpxOp, DpxType),
}

/// What [`IntOp3::Dpx`] computes of its operands `(a, b, c)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DpxOp {
    /// `max(a, b, c)`.
    Max3,
    /// `min(a, b, c)`.
    Min3,
    /// `max(a + b, c)`, the sum wrapping at the lane width.
    AddMax,
    /// `min(a + b, c)`, the sum wrapping at the lane width.
    AddMin,
}

/// How [`IntOp3::Dpx`] reads its words: one 32-bit lane or two 16-bit ones (each independent), signed or unsigned, and for
/// the signed forms whether a negative result is replaced by zero (`relu`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DpxType {
    /// `u32`.
    U32,
    /// `s32`.
    S32,
    /// `s32`, then `max(result, 0)`.
    S32Relu,
    /// Two `u16` lanes.
    U16x2,
    /// Two `s16` lanes.
    S16x2,
    /// Two `s16` lanes, each then `max(result, 0)`.
    S16x2Relu,
}

/// How [`IntOp3::Prmt`] reads its selector `c`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrmtMode {
    /// No mode: four 4-bit selectors, the low three bits naming the source byte and the top one replicating its sign.
    Bytes,
    /// `.f4e`: forward four-byte extract at `c & 3`.
    F4e,
    /// `.b4e`: backward four-byte extract.
    B4e,
    /// `.rc8`: replicate one byte.
    Rc8,
    /// `.ecl`: edge clamp left.
    Ecl,
    /// `.ecr`: edge clamp right.
    Ecr,
    /// `.rc16`: replicate one halfword.
    Rc16,
}

/// A unary math / activation op. Variant names line up with the FKC §4.1
/// graph-`Op` vocabulary, so [`crate::derive_pattern`] maps them by name —
/// **except** the increment-0a scalar-fn extension (`Erfc` through `Lgamma`),
/// which Fuel's `OpTag`/§4.1 vocabulary does not name yet: those lower and
/// validate like any other op but are rejected by pattern derivation (an
/// honest miss — no invented tags) until Fuel adds the vocabulary.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryOp {
    /// Negation `-x`.
    Neg,
    /// Absolute value `|x|`.
    Abs,
    /// Square `x²`.
    Sqr,
    /// Square root `√x`.
    Sqrt,
    /// Reciprocal square root `1/√x`.
    Rsqrt,
    /// Reciprocal `1/x`.
    Recip,
    /// Natural exponential `eˣ`.
    Exp,
    /// Natural logarithm `ln x`.
    Log,
    /// Hyperbolic tangent.
    Tanh,
    /// Logistic sigmoid `1/(1+e⁻ˣ)`.
    Sigmoid,
    /// Rectified linear unit `x < 0 ? 0 : x` — NaN-propagating, -0.0-preserving
    /// (torch.relu convention; NOT IEEE `fmax(x, 0)` / [`BinaryOp::FmaxIeee`], which
    /// scrubs NaN and normalizes -0.0. [`BinaryOp::Max`] is NaN-propagating and
    /// keeps A on ties, so `Max(x, 0)` is bit-identical to this op).
    /// The distinguishing fact the `ReluElementwise` lift + the bespoke
    /// propagating kernel rest on; every executable site (cuda.rs, optimize.rs
    /// const-fold) matches this spelling.
    Relu,
    /// Gauss error function.
    Erf,
    /// Exact (erf-based) GELU — emits the FKC §4.1 `GeluErf` op (bare `Gelu` is
    /// the tanh approximation, per §4.1's B6/E2 resolution).
    Gelu,
    /// SiLU / swish `x·sigmoid(x)`.
    Silu,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Floor — round toward −∞.
    Floor,
    /// Ceil — round toward +∞.
    Ceil,
    /// Round to nearest (ties to even).
    Round,
    /// Sign `−1 / 0 / +1`.
    Sign,
    /// Heaviside step `x > 0 ? 1 : 0` (`heaviside(x, values=0)`; `step(0) = 0`).
    Step,
    // --- increment-0a scalar-fn extension (no FKC §4.1 name yet; see enum docs) ---
    /// Complementary error function `erfc x = 1 − erf x`.
    Erfc,
    /// Truncate — round toward zero (exact on finite values).
    Trunc,
    /// Base-2 exponential `2ˣ`.
    Exp2,
    /// `eˣ − 1`, accurate near 0.
    Expm1,
    /// Base-2 logarithm.
    Log2,
    /// Base-10 logarithm.
    Log10,
    /// `ln(1 + x)`, accurate near 0.
    Log1p,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Tangent.
    Tan,
    /// Arcsine (domain `[-1, 1]`).
    Asin,
    /// Arccosine (domain `[-1, 1]`).
    Acos,
    /// Arctangent.
    Atan,
    /// Inverse hyperbolic sine.
    Asinh,
    /// Inverse hyperbolic cosine (domain `[1, ∞)`).
    Acosh,
    /// Inverse hyperbolic tangent (domain `(-1, 1)`).
    Atanh,
    /// Cube root (defined for negative inputs, unlike `pow(x, 1/3)`).
    Cbrt,
    /// Log-gamma `ln|Γ(x)|`.
    Lgamma,
    // --- integer bit operations (kernel layer only; see [`UnaryOp::is_bit_op`]) ---
    /// Population count: the number of set bits of the operand's `w`-bit two's-complement pattern (`w` is the operand type's
    /// width, so `-1` at `I8` is 8, not 64). Integer operands only; the result has the **operand's type** (it always fits:
    /// at most `w`). Source: PTX ISA `popc.b32`/`popc.b64`; CUDA `__popc`/`__popcll`. At 8 and 16 bits the pattern is the
    /// type's own width (not the promoted `int`), which is the IR's definition; no source this lane read states it.
    Popc,
    /// Count of leading zero bits of the operand's `w`-bit pattern; `0` gives `w`. Integer operands only; the result has the
    /// operand's type (at `I8` the value is at most 8). Source: PTX ISA `clz.b32`/`clz.b64`; CUDA `__clz`/`__clzll`
    /// (`__clz(0) == 32`). A signed operand counts its pattern, so a negative value gives 0.
    ///
    /// **Guard (popcount and count-leading-zeros):** a SIMT or vector spelling of this
    /// operation, a vector popcount, or a popcount followed by a compare is held until reviewed.
    Clz,
    /// Bit reversal of the operand's `w`-bit pattern: bit `i` moves to bit `w - 1 - i`. Integer operands only; the result has
    /// the operand's type (a signed operand is read and returned as its pattern). Source: PTX ISA `brev.b32`/`brev.b64`; CUDA
    /// `__brev`/`__brevll`.
    Brev,
    // --- the CUDA libm set of ROADMAP U44 (docs/options-libm-members.md): float operands only; accuracy rows in `contract.rs` ---
    /// Inverse error function `erfinv(x)` (CUDA `erfinvf`/`erfinv`). The oracle does not compute it yet: a kernel using it is refused by name.
    Erfinv,
    /// Inverse complementary error function `erfcinv(x)` (CUDA `erfcinvf`). Not computed by the oracle yet: refused by name.
    Erfcinv,
    /// Scaled complementary error function `exp(x*x) * erfc(x)` (CUDA `erfcxf`). Not computed by the oracle yet: refused by name.
    Erfcx,
    /// Standard normal CDF `0.5 * erfc(-x / sqrt(2))` (CUDA `normcdff`/`normcdf`).
    Normcdf,
    /// Inverse of the standard normal CDF (CUDA `normcdfinvf`). Not computed by the oracle yet: refused by name.
    Normcdfinv,
    /// Gamma function `Γ(x)` (CUDA `tgammaf`/`tgamma`). Not computed by the oracle yet: refused by name.
    Tgamma,
    /// `sin(π x)` with the argument reduced exactly (CUDA `sinpif`/`sinpi`).
    Sinpi,
    /// `cos(π x)` with the argument reduced exactly (CUDA `cospif`/`cospi`).
    Cospi,
    /// Bessel function of the first kind, order 0 (CUDA `j0f`/`j0`). Not computed by the oracle yet: refused by name.
    J0,
    /// Bessel function of the first kind, order 1 (CUDA `j1f`/`j1`). Not computed by the oracle yet: refused by name.
    J1,
    /// Bessel function of the second kind, order 0 (CUDA `y0f`/`y0`). Not computed by the oracle yet: refused by name.
    Y0,
    /// Bessel function of the second kind, order 1 (CUDA `y1f`/`y1`). Not computed by the oracle yet: refused by name.
    Y1,
    /// Modified Bessel function of the first kind, order 0 (CUDA `cyl_bessel_i0f`, device only). Not computed by the oracle yet: refused by name.
    CylBesselI0,
    /// Modified Bessel function of the first kind, order 1 (CUDA `cyl_bessel_i1f`, device only). Not computed by the oracle yet: refused by name.
    CylBesselI1,
    /// Round half **away from zero** (C `round`/`roundf`): `round(2.5) == 3`, `round(-2.5) == -3`. **Not** [`UnaryOp::Round`], which is
    /// `rint` (ties to even: `rint(2.5) == 2`); the two must never be merged. Exact (CUDA Programming Guide Table 59).
    RoundAway,
}

impl UnaryOp {
    /// `true` for the integer bit operations ([`UnaryOp::Popc`], [`UnaryOp::Clz`], [`UnaryOp::Brev`]): they take an integer
    /// operand only, are defined at the operand's own width, and exist in the **kernel layer** (the typing of a plan body
    /// refuses them by name, and the plan gate admits no `UnaryOp` at an integer dtype).
    #[must_use]
    pub const fn is_bit_op(self) -> bool {
        matches!(self, UnaryOp::Popc | UnaryOp::Clz | UnaryOp::Brev)
    }
}

/// A non-infix binary op — lowered as a backend **function call** (`fmaxf`,
/// `powf`) or C operator (the `Cmp*` predicates and the increment-0c integer
/// ops), unlike the infix arithmetic [`ScalarExpr::Add`]/`Sub`/`Mul`/`Div`.
/// Variant names line up with the FKC §4.1 graph-`Op` vocabulary — except the
/// increment-0a extension (`Atan2` through `RemTrunc`), which §4.1 does not
/// name yet (see the [`UnaryOp`] docs; same honest-miss rule), the
/// increment-0b comparisons, whose §4.1 names drop the `Cmp` prefix
/// (`CmpEq` → `Equal`, `CmpNe` → `Ne`, `CmpLt` → `Lt`, `CmpLe` → `Le`,
/// `CmpGt` → `Gt`, `CmpGe` → `Ge` — the mapping lives in `pattern::binary_name`),
/// and the increment-0c bitwise/shift/logical ops, which neither `OpTag`
/// (fuel-kernel-seam-types 0.10.2) nor Fuel's `lower_op_kind` dispatch table
/// names — those ops lower and validate but emit NO contract (honest miss).
///
/// # Op × dtype admissibility (increment 0c — audited against the bespoke surface)
///
/// The compute-dtype legality table, enforced at the TOP of `plan::build_plan`
/// (`check_int_op_admissibility`, every `Access` arm) with independent
/// emitter backstops in `cuda::binary_int` / `cuda::binary_f32` / `binary_f64`
/// and the JIT's `dtype_compatible`. "int" = `I32`/`I64`/`S8`(FKC `I8`)/`U8`.
///
/// | op set                                          | f16/bf16/f32/f32s/f64 | I32/I64 | S8/U8 | evidence / semantics |
/// |-------------------------------------------------|-----------------------|---------|-------|----------------------|
/// | infix `Add`/`Sub`/`Mul`                         | legal                 | legal   | legal | wrapping two's-complement (see below); bespoke `reduce_sum_int`/`reduce_prod_int` carry int +/× |
/// | infix `Div`                                     | legal                 | REJECT  | REJECT| bespoke elementwise div is `_fp`-only (`binary_div_fp.cu`); C `/` div-by-zero is device-UB |
/// | every [`UnaryOp`]                               | legal (0a/0b gates)   | REJECT  | REJECT| bespoke unary elementwise surface is `_fp`-only |
/// | `Max`/`Min`/`Pow`/`Rem` + 0a fns                | legal (Nextafter f32/f64) | REJECT | REJECT | float device fns only; no bespoke int instantiation |
/// | `CmpEq`…`CmpGe`                                 | legal                 | REJECT  | REJECT| bespoke cmp is `_fp`-only (`binary_cmp_*_fp.cu`) |
/// | `BitAnd`/`BitOr`/`BitXor`/`Shl`/`Shr`           | REJECT                | legal   | legal, LEAF operands only | bespoke `binary_bitwise_*_int.cu` instantiates i32/i64; 8-bit legal per the 0c charter with the promote-then-truncate semantics documented per variant — and at `S8`/`U8` every operand must be a leaf `Input` (a composed operand observes the un-truncated promoted value when inlined but the truncated 8-bit tmp when hoisted, so its result would depend on DAG sharing; see `plan::check_int_op_admissibility` rule 3) |
/// | `LogicalAnd`/`LogicalOr`/`LogicalXor`           | REJECT                | REJECT  | U8 only, LEAF operands only | bespoke `binary_logical_*_bool.cu` instantiates ONLY `uint8_t` (Bool); the `!= 0` tests observe un-truncated composed values, so the same 8-bit leaf-operand pin applies |
/// | `Const`/`Param` leaves in the body              | legal (Param f32-only)| REJECT  | REJECT| a `Const` is spelled as an f64 C literal — at an int dtype it would silently run double math (and f64 cannot represent all i64); an int-literal speller is a follow-up |
///
/// **Integer wrapping semantics.** For `I32`/`I64`, infix `+ - *` lower to the
/// native C operators. Signed arithmetic overflow remains formally UB in ALL
/// current ISO C++ standards — C++20 (P0907) standardized the two's-complement
/// REPRESENTATION, shifts, and narrowing conversions, NOT arithmetic overflow,
/// which stays UB in C++20 and C++23. The wrapping contract therefore rests on
/// the NVCC/PTX lowering: every CUDA target compiles `+ - *` to the wrapping
/// two's-complement PTX forms (`add.s32`/`mul.lo.s64`) — observed-defined,
/// matched by the bespoke `reduce_sum_int.cu`/`reduce_prod_int.cu` kernels'
/// native-operator int accumulation, and the same architecture-inherited
/// reliance the bespoke right-shift kernel documents for arithmetic `>>`.
/// For `S8`/`U8`, C integer promotion widens both operands to
/// `int`, the arithmetic is exact in `int` (no 8-bit pair can overflow it),
/// and the store truncates back to 8 bits — mod-2⁸ wrapping by construction
/// (well-defined for `unsigned char`; implementation-defined-but-two's-
/// complement for `signed char` on every CUDA compiler, standardized by
/// C++20). "Exact"/`correctly_rounded` for these ops means exact WRAPPING
/// semantics, not infinite-precision arithmetic.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryOp {
    /// Elementwise maximum — **NaN-propagating** (`torch.maximum`; commutative).
    /// Deliberately distinct from [`BinaryOp::FmaxIeee`] (NaN-suppressing).
    Max,
    /// Elementwise minimum — **NaN-propagating** (`torch.minimum`; commutative).
    /// Deliberately distinct from [`BinaryOp::FminIeee`] (NaN-suppressing).
    Min,
    /// Power `aᵇ` (not commutative).
    Pow,
    /// Floored remainder — `a - floor(a/b)·b`, sign-of-divisor (`torch.remainder`,
    /// Fuel's `Op::Rem`; not commutative). Distinct from C `fmod` (sign-of-dividend
    /// — that is [`BinaryOp::RemTrunc`]); never merge the two.
    Rem,
    // --- increment-0a scalar-fn extension (no FKC §4.1 name yet; see UnaryOp docs) ---
    /// Four-quadrant arctangent `atan2(a, b)` — `a` is `y`, `b` is `x` (not
    /// commutative; the ±0 quadrant conventions are IEEE's).
    Atan2,
    /// `copysign(a, b)` — bit-level sign transfer: magnitude of `a`, sign bit of
    /// `b`, including signed zero and the sign of a NaN payload (not commutative).
    Copysign,
    /// `nextafter(a, b)` — the next representable value after `a` toward `b`, in
    /// the **kernel dtype's own lattice** (bit-level). f16/bf16 are rejected as an
    /// honest miss: the half path computes promoted-to-f32, which would step the
    /// f32 lattice and round back to `a` — the wrong neighbor, silently.
    Nextafter,
    /// IEEE-754 `maxNum` (CUDA `fmaxf`) — **NaN-suppressing**: if exactly one
    /// operand is NaN, returns the other. DISTINCT from the house NaN-propagating
    /// [`BinaryOp::Max`]; never alias or merge them (the reference kernel
    /// `binary_maximum_fp.cu` reserves `fmaxf` for exactly this separate op).
    FmaxIeee,
    /// IEEE-754 `minNum` (CUDA `fminf`) — NaN-suppressing dual of
    /// [`BinaryOp::FmaxIeee`]; distinct from the NaN-propagating [`BinaryOp::Min`].
    FminIeee,
    /// Truncated remainder — C `fmod`, sign-of-**dividend** (`torch.fmod`; not
    /// commutative). Distinct from the floored [`BinaryOp::Rem`] (sign-of-divisor).
    RemTrunc,
    // --- increment-0b comparison predicates (FKC §4.1 names them: `Equal`/`Ne`/
    // `Lt`/`Le`/`Gt`/`Ge`, "→ U8 mask") ---
    //
    // Semantics (all six): the IEEE-754 ordered/unordered comparison of the two
    // operands in the COMPUTE dtype, producing EXACTLY 1.0 or 0.0 in that dtype
    // (the C ternary `a < b ? 1.0f : 0.0f`). NaN semantics are the C operators':
    // any comparison with a NaN operand is FALSE — except `CmpNe`, which is TRUE.
    // f16/bf16 compare via promote-to-f32, which is EXACT: half→f32 is a lossless,
    // order-preserving embedding, so the f32 compare decides identically to a
    // native half compare (and demoting the exact 1.0/0.0 back is exact) — unlike
    // Nextafter, no lattice is stepped. Nested inside a float body a Cmp* is just
    // an inline 0.0/1.0 float (the mask-multiply `dy * (x > 0)` shape); as a
    // TOP-LEVEL body it may pair with `OpDef::elementwise_pred`'s `out_dtype =
    // Some(U8)` to store the predicate as a `u8` 1/0 mask (exact — see `plan`'s
    // `assert_valid_out_dtype`). NEVER rewrite `CmpEq(x, x)` to 1.0: it is FALSE
    // for NaN `x` (and dually `CmpNe(x, x)` is TRUE for NaN).
    /// Equality `a == b ? 1 : 0` (NaN == anything is false, including NaN == NaN).
    CmpEq,
    /// Inequality `a != b ? 1 : 0` — the one comparison that is TRUE on NaN
    /// operands (`NaN != x` for every `x`, including NaN).
    CmpNe,
    /// Less-than `a < b ? 1 : 0` (false on any NaN operand).
    CmpLt,
    /// Less-or-equal `a <= b ? 1 : 0` (false on any NaN operand; `-0 <= +0` true).
    CmpLe,
    /// Greater-than `a > b ? 1 : 0` (false on any NaN operand).
    CmpGt,
    /// Greater-or-equal `a >= b ? 1 : 0` (false on any NaN operand).
    CmpGe,
    // --- increment-0c integer bitwise / shift / logical ops (INT-ONLY — see the
    // admissibility table in the enum docs; no FKC §4.1/OpTag name, no
    // lower_op_kind dispatch spelling ⇒ no contract, honest miss) ---
    /// Bitwise AND `a & b` — int-only (`I32`/`I64`/`S8`/`U8`). Matches
    /// `binary_bitwise_and_int.cu`'s `BitwiseAndFunctor` (`return a & b;`)
    /// exactly: no rounding, no overflow. On `S8`/`U8` the C integer promotion
    /// (sign-/zero-extend to `int`) followed by the 8-bit store truncation is
    /// bit-identical to a native 8-bit AND.
    BitAnd,
    /// Bitwise OR `a | b` — int-only; `binary_bitwise_or_int.cu` semantics.
    /// Same promotion/truncation reasoning as [`BinaryOp::BitAnd`].
    BitOr,
    /// Bitwise XOR `a ^ b` — int-only; `binary_bitwise_xor_int.cu` semantics.
    /// Same promotion/truncation reasoning as [`BinaryOp::BitAnd`].
    BitXor,
    /// Bitwise left shift `a << b` — int-only. Matches
    /// `binary_bitwise_left_shift_int.cu` exactly: the RAW C `<<`, no masking
    /// or clamping. Caveat carried verbatim from the bespoke kernel:
    /// out-of-range shift amounts (`b < 0` or `b >= 8 * sizeof(promoted T)`)
    /// are undefined behavior in C/C++ on signed types — PyTorch documents the
    /// result as undefined/hardware-dependent there too, so we inherit the
    /// architecture's behavior rather than masking; callers who need defined
    /// behavior clamp `b` before launch. Left-shifting a negative value is
    /// likewise formally UB pre-C++20 (wrapping two's-complement in practice
    /// on every CUDA target; C++20 standardizes it). **8-bit note:** `S8`/`U8`
    /// operands promote to `int` BEFORE the shift, so the effective shift
    /// width is 32 (amounts 8..31 are in-promoted-range, where a native 8-bit
    /// shift would have no defined range at all) and the store truncates the
    /// 32-bit result mod 2⁸ — for in-range amounts this equals the native
    /// 8-bit wrapping shift. Formal-UB caveat, carried honestly: a promoted
    /// result that overflows `int` (e.g. `200 << 24`) is still formally UB
    /// pre-C++20 (C++20 defines it as mod-2³²), and while nvcc via forge
    /// compiles C++20, the headerless nvrtc path passes no `-std` flag — on
    /// NVCC/PTX both observably wrap, the same architecture-inherited
    /// contract as the bespoke shift kernels. Bespoke has no 8-bit
    /// instantiation to defer to; these promotion-composition semantics are
    /// the documented 0c contract. At `S8`/`U8` both operands must be leaf
    /// `Input`s (the plan gate's 8-bit composition pin — the shift AMOUNT and,
    /// for `Shr`, the shifted value observe the un-truncated promoted value,
    /// so a composed operand's result would depend on DAG sharing).
    ///
    /// **At the kernel layer the count is defined (0.38.3; PM ruling 2026-10-31,
    /// `docs/int-div-shift-semantics.md`).** The kernel interpreter and the cpu-c kernel emitter
    /// read the count's bits as unsigned and take it modulo the promoted width: 64 for a 64-bit
    /// type, **32 for every narrower one, `S8`/`U8` included** (promote-then-truncate, unchanged).
    /// `Shl` discards the bits shifted out and is defined for a negative or overflowing left
    /// operand. The plan-level referee, `oracle::evaluate`, takes the count the same way since 0.39.1
    /// (it used to answer `0` or the sign fill). The caller contract above still describes what a
    /// plan-path emitter may rely on until each emitter adopts the rule (ROADMAP E16).
    Shl,
    /// Bitwise right shift `a >> b` — int-only. Matches
    /// `binary_bitwise_right_shift_int.cu` exactly: **arithmetic** shift on
    /// signed types (`I32`/`I64`/`S8` — the sign bit replicates; formally
    /// implementation-defined pre-C++20, but NVCC/MSVC/GCC/Clang all lower
    /// signed `>>` to the arithmetic PTX `shr.s32`/`shr.s64`, the reliance the
    /// bespoke kernel pins) and **logical** shift on `U8` (zero-extension —
    /// the natural unsigned semantics). Out-of-range amounts (`b < 0` or
    /// `b >= 8 * sizeof(promoted T)`) inherit the architecture's behavior,
    /// same caller contract as [`BinaryOp::Shl`]. `S8`/`U8` promote to `int`
    /// first (sign-/zero-extended), so the 8-bit result always fits and the
    /// store truncation is exact. Same 8-bit leaf-operand pin as
    /// [`BinaryOp::Shl`]: `Shr` observes the un-truncated promoted value of a
    /// composed operand in BOTH positions (the shifted value's high bits and
    /// the amount), so at `S8`/`U8` both operands must be leaf `Input`s. At the kernel layer the
    /// count is taken modulo the promoted width (see [`BinaryOp::Shl`]).
    Shr,
    /// Logical AND — **U8 (Bool) only**. Matches `binary_logical_and_bool.cu`'s
    /// `LogicalAndFunctor` exactly: `(a != 0 && b != 0) ? 1 : 0` — each input
    /// is NORMALIZED to 0/1 before the op, so the output is strictly 0 or 1
    /// even for unnormalized byte inputs (e.g. `2 && 4 == 1`, never `2 & 4 == 0`).
    /// Operands must be leaf `Input`s (the plan gate's 8-bit composition pin:
    /// the `!= 0` test observes the un-truncated promoted value of a composed
    /// operand — `255+1` is 0 truncated but 256 promoted — so its result would
    /// depend on DAG sharing); U8 is this op's only dtype, so the pin always
    /// applies. Same contract for [`BinaryOp::LogicalOr`]/[`BinaryOp::LogicalXor`].
    LogicalAnd,
    /// Logical OR — U8 only; `binary_logical_or_bool.cu`:
    /// `(a != 0 || b != 0) ? 1 : 0`, same normalization contract as
    /// [`BinaryOp::LogicalAnd`].
    LogicalOr,
    /// Logical XOR (boolean inequality) — U8 only; `binary_logical_xor_bool.cu`:
    /// `((a != 0) != (b != 0)) ? 1 : 0`, same normalization contract as
    /// [`BinaryOp::LogicalAnd`].
    LogicalXor,
    // --- the CUDA libm set of ROADMAP U44 (docs/options-libm-members.md) ---
    /// `hypot(a, b) = sqrt(a² + b²)` without intermediate overflow or underflow (CUDA `hypotf`/`hypot`: 3 / 2 ULP). Commutative.
    Hypot,
    /// Reciprocal of `hypot`: `1 / hypot(a, b)` (CUDA `rhypotf`/`rhypot`, device only). Commutative.
    Rhypot,
    /// `ldexp(a, n) = a * 2^n` (also C `scalbn` and `scalbln`): **the second operand is the exponent `n` carried in the SAME float
    /// type and must be an integer value with `|n| <= 2^24` (`F32`) or `2^53` (`F64`)**; `check_kernel` accepts it only when it is
    /// syntactically an integer (a `Cast` from an integer type, or an integer-valued constant within the bound) and refuses anything
    /// else by name; an emitter casts it back to `int` at the call (`ldexpf(a, (int)n)`). Exact (Table 60). Not commutative.
    Ldexp,
    /// IEEE `remainder(a, b) = a - rint(a/b) * b` (ties to even; C `remainder`): **not** the floored [`BinaryOp::Rem`] and **not**
    /// the truncated [`BinaryOp::RemTrunc`] (`fmod`). Exact (Table 53). Not commutative.
    RemIeee,
    /// Positive difference `fdim(a, b) = max(a - b, 0)` (C `fdim`; NaN if either is NaN). Exact (Table 53). Not commutative.
    Fdim,
    /// Bessel function of the first kind of order `n` (`jn(n, x)`): `a` is the order `n`, carried as an integer-valued float with the
    /// same rule and bound as [`BinaryOp::Ldexp`]'s exponent; `b` is `x`. Not computed by the oracle yet: refused by name.
    Jn,
    /// Bessel function of the second kind of order `n` (`yn(n, x)`): operands as [`BinaryOp::Jn`]. Not computed by the oracle yet: refused by name.
    Yn,
}

impl BinaryOp {
    /// `true` for the comparison predicates (`CmpEq`…`CmpGe`) — the ops whose
    /// value is exactly 1.0/0.0 and which may drive a `u8`-mask output
    /// ([`OpDef::elementwise_pred`]).
    #[must_use]
    pub fn is_cmp(self) -> bool {
        matches!(
            self,
            BinaryOp::CmpEq
                | BinaryOp::CmpNe
                | BinaryOp::CmpLt
                | BinaryOp::CmpLe
                | BinaryOp::CmpGt
                | BinaryOp::CmpGe
        )
    }

    /// `true` for the increment-0c INT-ONLY ops (bitwise/shift/logical) — the
    /// ops that lower via `cuda::binary_int` and are legal ONLY at the integer
    /// compute dtypes (`I32`/`I64`/`S8`/`U8`; logical narrows further to `U8`
    /// — see [`BinaryOp::is_logical`]). Float dtypes validate-reject at the
    /// plan gate; the float spellers carry an independent panic backstop.
    #[must_use]
    pub fn is_int_only(self) -> bool {
        matches!(
            self,
            BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::LogicalAnd
                | BinaryOp::LogicalOr
                | BinaryOp::LogicalXor
        )
    }

    /// `true` for the logical (0/1-normalizing) ops — legal at `U8` (the FKC
    /// Bool spelling) ONLY, per the bespoke surface: `binary_logical_*_bool.cu`
    /// instantiates exactly `uint8_t`, no wider int.
    #[must_use]
    pub fn is_logical(self) -> bool {
        matches!(
            self,
            BinaryOp::LogicalAnd | BinaryOp::LogicalOr | BinaryOp::LogicalXor
        )
    }
}

/// Whether `e`'s value is a **moved operand** rather than a computed one.
///
/// **KISS-OPS-6.16-0009.** An op whose §6.13 decomposition contains no
/// arithmetic *computes nothing, so there is nothing to round*: its result is
/// the moved operand, bits exact per §6.8-0010(a) — **payload and sign included
/// for a NaN, preserved exactly.** A narrow-float lowering that promotes to
/// `f32`, selects, and rounds back is therefore non-conforming for such an op.
///
/// `max_prop`/`min_prop` are the canonical case: their decomposition is
/// comparison-and-`select`, which is why this returns `true` through them.
///
/// # Why this is a property of the WHOLE body, not of one op
///
/// The clause is about what reaches the store. `max(a, b)` alone must move bits.
/// `max(a, b) + c` need not — the addition legitimately computes, and
/// **KISS-OPS-6.16-0010 requires it to quiet a signalling NaN**, so a round-trip
/// there is not merely allowed but demanded. Removing the round-trip globally
/// would conform to 0009 and **break 0010**; the decomposition decides, and it
/// decides per body.
///
/// # Deliberately conservative
///
/// Only [`ScalarExpr::Input`] counts as a moving leaf. A `Const` is a value this
/// crate renders rather than one it moves, and a `Param`/`Coord`/`Reduced` is not
/// an element of the operand at all — none of them has narrow-float bits to
/// preserve. **Returning `false` costs a conforming round-trip; returning `true`
/// wrongly would emit a type the caller does not expect**, so the asymmetry is
/// deliberate.
#[must_use]
pub fn is_bit_move(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Input(_) => true,
        // NaN-propagating min/max ARE comparison-and-select (§6.13). The
        // IEEE-suppressing `FmaxIeee`/`FminIeee` are deliberately NOT here: they
        // are a different op with a different decomposition, and this workspace
        // keeps that distinction exactly because the two diverge on NaN.
        ScalarExpr::Binary(BinaryOp::Max | BinaryOp::Min, a, b) => is_bit_move(a) && is_bit_move(b),
        // A select moves one of its arms; the CONDITION may compute freely,
        // because its value is tested rather than stored.
        ScalarExpr::Select(_, a, b) => is_bit_move(a) && is_bit_move(b),
        _ => false,
    }
}

/// The body's result is the operand's **bits, with at most a SIGN-BIT edit**.
///
/// Wider than [`is_bit_move`], which admits only bodies that move bits
/// *unaltered*. `neg`, `abs` and `copysign` alter exactly one bit and compute
/// nothing — so like a pure move they have **no rounding step for a narrow-float
/// store to apply**, and re-encoding their result through a codec is the same
/// defect KISS-OPS-6.16-0009 names.
///
/// # Why this is separate rather than folded into `is_bit_move`
///
/// The two predicates answer different questions and the emitters need both.
/// `is_bit_move` says *"the result IS one of the operands"*, so a leaf can be
/// selected verbatim. This says *"the result is derivable from one operand's
/// bytes without arithmetic"*, which still needs a spelling — `x ^ 0x80` is not
/// `x`. A backend that conflated them would emit the operand where it owed a
/// sign flip.
///
/// # The defect this exists to close, measured
///
/// `is_bit_move` covered `Input`/`Max`/`Min`/`Select` — the no-sign-edit subset
/// — so `unpopped-cpu-c` emitted, for `neg` at `f8e5m2`:
///
/// ```text
/// out[i] = unpopped_f8e5m2_store((-unpopped_f8e5m2_load(in0[i])));
/// ```
///
/// Promote to `f32`, negate, re-encode. The E5M2 store codec collapses every NaN
/// to `0x7F`, and E5M2 has six NaN encodings — **so a negated NaN lost its
/// payload and its sign**, where the operation is defined to flip exactly one
/// bit. `f8e4m3fn` has two NaN encodings (`0x7F`/`0xFF`), so its sign is
/// representable too and was lost the same way.
/// # ⚠️ ITS SUBJECT IS ONE `ScalarExpr`, AND AT A REDUCTION THAT IS NOT THE FOLD
///
/// A reduction's combine lives in the [`Access`] variant, **outside any
/// expression this function can see**. So it answers about the expression handed
/// to it and is silent about the fold wrapped around it.
///
/// ⚠️ **AND WHICH FIELD HOLDS THE ELEMENT EXPRESSION DIFFERS BY ACCESS SHAPE.**
/// There is no single safe field. Measured:
///
/// ```text
///                          plan.body                 element expr lives in
/// Access::Reduction        Input(0)      -> TRUE     plan.body  (post is separate)
/// Access::RowReduce        Reduced(0)    -> false    stages[i].pre
/// ```
///
/// [`OpDef::reduction_axes`] sets `body` to the caller's **per-element**
/// expression and keeps the epilogue in `Access::Reduction::post`.
/// [`OpDef::row_reduce`] does the **opposite** — `body` IS the epilogue, and the
/// elements are the stages' `pre`. **A caller that learned one shape and
/// generalised will guard the wrong field on the other**, in whichever
/// direction they happened to learn first.
///
/// **So this function alone is not enough at any reduction site.** Pair the
/// element expression with its fold and use [`is_bit_move_reduce`]:
///
/// ```text
/// Access::Reduction   is_bit_move_fold_output(access.op, plan.body,   &access.post)
/// Access::Scan        is_bit_move_fold_output(access.op, &access.pre, &access.post)
/// Access::Window      is_bit_move_fold_output(access.op, &access.pre, &access.post)
/// Access::RowReduce   is_bit_move_row_reduce_output(&stages, &epilogue)
/// Access::Contraction ALWAYS COMPUTED -- there is no call to make
/// ```
///
/// ⚠️ **`Contraction` has a row because "no predicate applies" is an ANSWER, and
/// its absence read as an oversight.** Raised by the Claim Auditor 2026-09-09:
/// their derivation excludes it (`is_fold_shaped` needs `op` or `stages`, and it
/// has neither), **and a shape a caller cannot classify from this table is
/// exactly the failure the Scan/Window rows were added to stop.**
///
/// **The ruling, and it is structural rather than a policy choice:**
/// `out[m,n] = epilogue(Σ_k lhs[m,k] · rhs[k,n])`. The K-fold is a **sum over
/// products**, and this variant carries **no operator field at all** — `accum` is
/// an [`AccumSpec`], an accumulation *precision* policy, not an operator choice.
/// So under §6.16-0011, tracing inputs→output always crosses arithmetic **whatever
/// the epilogue does**, and §6.16-0010 governs. **A `Sum` fold is computed under a
/// pure-move post; a contraction cannot even express a non-sum fold.**
///
/// **Pinned by `a_contraction_cannot_express_a_non_sum_fold`**, which destructures
/// this variant's exact field set: adding an operator field to `Contraction` fails
/// to compile there, because it would make this ruling false.
///
/// ⚠️ **All FOUR fold-shaped variants are listed because the earlier table
/// listed TWO** — the two whose repair was in front of me — **and asserted the
/// classification was fixed.** `Scan` and `Window` were never checked; they turn
/// out to carry `(op, pre, post)`, mapping directly onto the single-fold helper,
/// **but that was a fact nobody had measured when it was claimed.** Pinned by
/// `every_fold_shape_has_a_correct_predicate_call`, which also asserts a
/// one-stage `RowReduce` agrees with a `Reduction` where the two helpers
/// overlap.
///
/// ⚠️ **This table used to prescribe `is_bit_move_reduce(stage.op, &stage.pre)`
/// per stage for `RowReduce`, and that was WRONG for every stage after the
/// first.** That predicate runs the leaf policy `false`, so a stage whose `pre`
/// references an earlier `Reduced(_)` scores false, and a legitimately all-move
/// multi-stage row-reduction is classified **computed**. **It fails SAFE —
/// quieting where it could have preserved — which is exactly why it sat here
/// unchallenged: a consumer following it emits conforming-but-pessimised code
/// and has no symptom to report.** Pinned by
/// `the_old_per_stage_prescription_disagrees_with_the_shape_predicate`.
///
/// Without the fold, `Input(0)` reads TRUE for a **sum**-fold exactly as for a
/// **max**-fold, and routing on that sends an arithmetic reduction down a
/// bit-move path — the same KISS-OPS-6.16-0010 breakage as stripping the
/// round-trip globally, arriving through a predicate that looks precisely
/// applicable.
///
/// ⚠️ **A FURTHER QUESTION THIS DOES NOT ANSWER, and neither does
/// [`is_bit_move_reduce`]:** whether the fold's result reaches the OUTPUT
/// un-arithmetic'd. For `Access::Reduction` with an identity `post` they
/// coincide. For `RowReduce` the epilogue decides — softmax's stability-max
/// stage is a `Max` fold whose result feeds an arithmetic shift, so it is a move
/// by this predicate and a compute in the kernel. **§6.16-0009 does not state
/// which the obligation attaches to; routed to KISS. Do not encode an answer
/// here while it is open.** (Found by baracuda 2026-09-05 auditing call sites.)
///
#[must_use]
pub fn is_bit_or_sign_move(e: &ScalarExpr) -> bool {
    moves(e, false)
}

/// The shared walk behind [`is_bit_or_sign_move`] and
/// [`is_bit_move_fold_output`], parameterised by ONE thing: whether a
/// [`ScalarExpr::Reduced`] leaf counts as a move.
///
/// One walk rather than two, because two copies of a normative rule is the
/// defect this workspace keeps removing — and the two policies differ in exactly
/// one arm, which a duplicated walker would let drift.
fn moves(e: &ScalarExpr, reduced_is_leaf: bool) -> bool {
    match e {
        // A fold result is a move ONLY where the caller has already accounted for
        // the fold. See `is_bit_move_fold_output` for why this is not simply
        // `true` in the public predicate.
        ScalarExpr::Reduced(_) => reduced_is_leaf,
        ScalarExpr::Input(_) => true,
        // Exactly one bit changes and nothing is computed.
        ScalarExpr::Unary(UnaryOp::Neg | UnaryOp::Abs, a) => moves(a, reduced_is_leaf),
        // Magnitude bits from `a`, sign bit from `b`. Both must be bit-derived:
        // a computed `b` would have gone through a rounding step of its own.
        ScalarExpr::Binary(BinaryOp::Copysign, a, b) => {
            moves(a, reduced_is_leaf) && moves(b, reduced_is_leaf)
        }
        // As `is_bit_move`, but the arms may themselves carry a sign edit —
        // `max(neg(a), b)` still yields one operand's bytes.
        ScalarExpr::Binary(BinaryOp::Max | BinaryOp::Min, a, b) => {
            moves(a, reduced_is_leaf) && moves(b, reduced_is_leaf)
        }
        ScalarExpr::Select(_, a, b) => moves(a, reduced_is_leaf) && moves(b, reduced_is_leaf),
        _ => false,
    }
}

/// Whether a **reduction stage** moves bits: the fold preserves them AND its
/// per-element expression does.
///
/// ⚠️ **WHICH FIELD HOLDS THE ELEMENT EXPRESSION DIFFERS BY [`Access`] SHAPE, AND
/// THIS DOC DELIBERATELY DOES NOT RESTATE WHICH.** The table lives on
/// [`is_bit_or_sign_move`] and is pinned by a test; **read it there.**
///
/// A second copy of that fact is what produced the defect this paragraph
/// replaces. The correct table was written on the neighbouring function while
/// **this** doc kept saying "not with `plan.body`, which for a reduction is the
/// epilogue" — true for `RowReduce`, false for `Access::Reduction`, and sitting
/// on the function a caller about to call it actually reads. **The pointer in
/// the same sentence as the falsehood does not help: by the time you follow it
/// you have already been told the wrong thing.**
///
/// # The ruling this encodes
///
/// **KISS #416.** `Max`/`Min` fold by comparison and select, so the result **is
/// one of the input elements** and no arithmetic occurs — a MOVE under
/// KISS-OPS-6.16-0009, bits preserved exactly. `Sum`/`Prod`/`Mean` produce a
/// value that is **not** any input element — COMPUTED, under §6.16-0010, and
/// they MUST quiet a signalling NaN.
///
/// **Arity does not change character:** `max`/`min` on two operands is the binary
/// case and a max-reduction the N-ary case of the same comparison-and-select,
/// which is why the arms here mirror [`is_bit_or_sign_move`]'s `Max`/`Min`.
///
/// # ⚠️ "ONE OF THE INPUT ELEMENTS" DOES NOT MEAN "A UNIQUE ONE"
///
/// **Reduction order is deliberately unpinned**, so when several elements tie —
/// and every NaN ties, since `Max`/`Min` here are NaN-propagating — **which
/// element's bits survive is schedule-dependent.** Two conformant
/// implementations may return different NaN payloads for the same input and both
/// be right.
///
/// **So a conformance vector MUST NOT pin a particular surviving payload.** It
/// can require that the result IS one of the input encodings; requiring *which*
/// over-constrains and fails conformant implementations. Stated here because the
/// next person to write a test against this predicate is the one who needs it.
///
/// # A new fold defaults to "not a move"
///
/// [`ReduceOp`] is a closed enum, so adding a variant is a breaking change its
/// author will see — but this `matches!` would not error, it would answer
/// `false`. That is the **conservative** direction: an unclassified fold keeps
/// its rounding step rather than silently acquiring a bit-move path.
#[must_use]
#[deprecated(
    since = "0.10.0",
    note = "answers a FOLD question for shapes that may have several folds. Use \n            `is_bit_move_fold_output` (Access::Reduction) or \n            `is_bit_move_row_reduce_output` (Access::RowReduce), whose signatures \n            cannot be satisfied without naming the whole input->output path"
)]
pub fn is_bit_move_reduce(op: ReduceOp, e: &ScalarExpr) -> bool {
    matches!(op, ReduceOp::Max | ReduceOp::Min) && is_bit_or_sign_move(e)
}

/// The undeprecated internal twin of [`is_bit_move_reduce`].
///
/// Exists so the crate's own callers do not have to `allow(deprecated)` — an
/// `allow` at a call site silences the warning for everything under it, so
/// routing internal use through a private fn keeps the deprecation meaning
/// exactly what it says: **do not ask the fold question without the path.**
fn bit_move_reduce(op: ReduceOp, e: &ScalarExpr) -> bool {
    matches!(op, ReduceOp::Max | ReduceOp::Min) && is_bit_or_sign_move(e)
}

/// The sign and magnitude bit masks for a narrow float's **raw storage word**,
/// or `None` for a dtype the move path does not serve.
///
/// # ⚠️ ROUTING A MOVE IS NECESSARY AND NOT SUFFICIENT — YOU MUST ALSO SPELL IT
///
/// [`is_bit_or_sign_move`] and [`is_bit_move_fold_output`] answer *"is the output
/// a moved operand?"* **They say nothing about how an emitter SPELLS the move, and
/// the native narrow operators destroy exactly the bits the predicate exists to
/// protect.**
///
/// **Measured on sm_89 by baracuda** — REPORTED here; this workspace has no CUDA
/// hardware and did not reproduce it:
///
/// ```text
/// -bf16(0x7F81)         = 0x7FFF     want 0xFF81
/// __habs(bf16 0x7F81)   = 0x7FFF     want 0x7F81
/// -f16(0x7C01)          = 0x7FFF     want 0xFC01
/// __habs(f16 0x7C01)    = 0x7FFF     want 0x7C01
/// ```
///
/// ⚠️ **So a correctly-routed, correctly-gated kernel that emits `(-red0)` is
/// NON-CONFORMING.** baracuda shipped exactly that, and separately found
/// `reduce_max(abs(x))` — how a quantisation scale is computed, not a corner —
/// emitting `fabsf` over a storage word after routing narrow.
///
/// **Every move op inside the element expression or the epilogue needs a raw-bit
/// spelling.** `unpopped-cpu-c` emits `(ct)((x) ^ sign)` and `(ct)((x) & mag)`.
///
/// # Why a function rather than a sentence
///
/// The mask is a normative fact — **which bit is the sign for this dtype** — and
/// by 2026-09-05 it was already derived independently in two places here:
/// `unpopped-cpu-c` keyed off a **ctype string**, the oracle off an **element
/// width**. They agreed, and a third consumer writing a fourth derivation is how
/// they stop agreeing. **A second copy of a normative rule is the defect this
/// workspace spent the day removing; this is the single source.**
#[must_use]
pub fn narrow_sign_masks(dt: ElementKind) -> Option<(u128, u128)> {
    match dt {
        ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2 => Some((0x80, 0x7F)),
        ElementKind::F16 | ElementKind::Bf16 => Some((0x8000, 0x7FFF)),
        _ => None,
    }
}

/// Whether a reduction's **observable output** is bit-preserved: the fold moves
/// bits AND every transformation between the fold and the output moves them too.
///
/// **This is the complete §6.16-0009 question for a reduction.**
/// [`is_bit_move_reduce`] answers only the FOLD half, which is sufficient only
/// when the post/epilogue is the identity.
///
/// # The ruling (KISS §6.16-0011, corrected text `3102b4c`)
///
/// §6.16-0009 attaches to the value that reaches the op's **observable output**.
/// ⚠️ **Trace from the op's INPUTS to the output — the fold ITSELF included.** If
/// every transformation along that path is a move, -0009 governs the whole; if
/// any is arithmetic, §6.16-0010 does.
///
/// ⚠️ **This doc said "trace from the FOLD to the output" until 2026-09-06**,
/// which omits the element leg — and that leg is load-bearing: `Max` over
/// `input(0) + input(1)` is a move fold over COMPUTED elements and is NOT a move.
/// **The function was always right** — it takes `element` as its own argument and
/// `the_reduce_predicate_separates_a_max_fold_from_a_sum_fold` pins that case.
/// **The prose inherited the clause's pre-correction phrasing from a relay.**
/// KISS's first §6.16-0011 push carried an inverted example, caught by an
/// automated reviewer on their #437 and fixed in `3102b4c`.
///
/// **Three legs, all required:**
///
/// ```text
/// inputs --> element expr --> FOLD --> post --> output
///            must move        must     must
///                             move     move
/// ```
///
/// ```text
/// element      fold   post              governs
/// input(0)     Max    Reduced(0)        -0009
/// input(0)     Max    Neg(Reduced(0))   -0009   <- inexpressible before this fn
/// input(0)     Max    Sqrt(Reduced(0))  -0010
/// input(0)     Sum    anything          -0010
/// in0 + in1    Max    Reduced(0)        -0010   <- the ELEMENT leg
/// ```
///
/// # ⚠️ THIS IS NOT REDUCTION-ONLY — THREE ACCESS SHAPES CARRY THE SAME TRIPLE
///
/// Every fold-shaped access has a monoid, a per-element expression and an
/// epilogue, and **all three have the same §6.16-0009 exposure.** Measured — the
/// fields exist under these names:
///
/// ```text
/// Access::Reduction   fold = op   element = plan.body   post = post
/// Access::Scan        fold = op   element = pre         post = post
/// Access::Window      fold = op   element = pre         post = post
/// Access::RowReduce   fold = stage.op  element = stage.pre   post = epilogue
/// ```
///
/// **Named `fold`, not `reduction`, deliberately.** The first name was
/// `is_bit_move_reduction_output`, and baracuda flagged before wiring it that a
/// caller would read "reduction" and leave scan and window on the old predicate
/// — **which is the same defect as every other round on this predicate: an
/// accurate artefact whose NAME is narrower than its truth.** Renamed before
/// publication rather than aliased after.
///
/// **Pass the post/epilogue for whichever [`Access`] shape you hold.**
/// The ruling was first stated over the variant and that was wrong: a
/// non-identity `post` on a `Reduction` does exactly what a `RowReduce` epilogue
/// does, so **the variant only CORRELATES with the boundary and the output IS
/// it.**
///
/// # ⚠️ WHY `Reduced` IS NOT SIMPLY A MOVE-LEAF IN [`is_bit_or_sign_move`]
///
/// The obvious fix for the case this function exists to reach — admit
/// `ScalarExpr::Reduced` as a leaf in the public predicate — **converts a safe
/// answer into a dangerous one.** An identity epilogue is bare `Reduced(0)`, so
/// it would start reading `true`, and a caller who checks only the epilogue
/// would route an identity post over a **Sum** fold as a move. That is the
/// §6.16-0010 breakage, reached by the exact caller shape that has already gone
/// wrong twice on this predicate.
///
/// **So the leaf policy lives here, where the signature cannot be satisfied
/// without naming the fold.** The safety is structural rather than documented:
/// there is no way to ask this question and forget the fold.
#[must_use]
pub fn is_bit_move_fold_output(fold: ReduceOp, element: &ScalarExpr, post: &ScalarExpr) -> bool {
    bit_move_reduce(fold, element) && moves(post, true)
}

/// The same §6.16-0011 question for the **`Access::RowReduce`** shape, whose
/// fields sit in the opposite places from [`Access::Reduction`].
///
/// # Why this exists, measured rather than anticipated
///
/// Asked by baracuda 2026-09-06: their CUDA emitter — the only one in the
/// portfolio that lowers `RowReduce` — promotes its accumulator
/// unconditionally, with **no bit-move path at all**. They could not tell
/// whether an all-move `RowReduce` was constructible, because every one they
/// build is softmax or rmsnorm and both carry arithmetic epilogues.
///
/// **It is constructible, and it plans** (see
/// `tests/an_all_move_row_reduce_is_expressible.rs`).
///
/// ⚠️ **And the cause of their gap was on THIS side.** Until now the
/// `is_bit_move_*` family covered only the `Reduction` shape, and this module's
/// own field table told a `RowReduce` caller to hand-assemble a per-stage
/// loop — **in the same breath as warning that "a caller that learned one shape
/// and generalised will guard the wrong field on the other".** The structural
/// safety [`is_bit_move_fold_output`] claims, that its signature cannot be
/// satisfied without naming the fold, **did not extend to the shape with more
/// folds in it.** An emitter with no helper to call is an emitter that gates on
/// nothing.
///
/// # The trace
///
/// §6.16-0011 traces the whole path from inputs to output, **every fold
/// included**. For this shape that is: every stage's fold op is a move-fold, and
/// every stage's `pre` and the `epilogue` are moves.
///
/// **The leaf policy is `true` throughout, and that is deliberate.** Stage `i`'s
/// `pre` may reference `Reduced(0..i)`, and by induction those stages are
/// themselves moves, so a `Reduced` leaf here IS a moved value. **This predicate
/// assumes an already-valid plan and does not re-check stage ordering** — a
/// forward reference is `plan`'s to reject, and duplicating that check here
/// would put the same rule in two places with no detector on their agreement.
///
/// # Refusals
///
/// **An empty `stages` is NOT a move.** There is no fold to trace, so the
/// question is malformed rather than affirmative, and returning `true` would
/// hand a caller a bit-move route for an op with no reduction in it.
#[must_use]
pub fn is_bit_move_row_reduce_output(stages: &[ReduceStage], epilogue: &ScalarExpr) -> bool {
    !stages.is_empty()
        && stages
            .iter()
            .all(|s| matches!(s.op, ReduceOp::Max | ReduceOp::Min) && moves(&s.pre, true))
        && moves(epilogue, true)
}

/// Whether `e` is an admissible operand of an int-reduction predicate `Cmp*`
/// node — the any/all/count fused-predicate shape (`count = Sum(in != 0)`,
/// `any`/`all`'s post cast-back). Admissible: a leaf [`ScalarExpr::Input`] or
/// [`ScalarExpr::Reduced`], or a [`ScalarExpr::Const`] of EXACTLY `0.0`/`1.0`
/// — the only values any/all/count ever compare against, and the only ones
/// that round-trip losslessly through `Const`'s dtype-oblivious f64 spelling
/// (see `backend::const_lit`; any other literal risks silently running double
/// math in an integer kernel). Anything else — a different Const value, or a
/// composed sub-expression — is out of scope for v1 and inadmissible.
///
/// SINGLE SOURCE OF TRUTH for this operand shape: this exact rule is checked
/// independently by three call sites that must never disagree —
/// `plan::check_int_op_admissibility` (rule 4, the validating gate),
/// `cuda::assert_no_int_div_or_const` (the emitter's independent backstop),
/// and `cuda::emit_reduction`'s `int_reduction_predicate`/`int_cmp_operand`
/// (the emitter that actually lowers the admitted shape to C). The rule
/// already drifted once between the gate and the emitter before this helper
/// existed (whole-branch-review finding, closing the composed-predicate
/// float-launder) — all three now call this function instead of re-deriving
/// the shape, so it cannot drift again.
#[must_use]
pub fn is_admissible_int_reduction_operand(e: &ScalarExpr) -> bool {
    matches!(e, ScalarExpr::Input(_) | ScalarExpr::Reduced(_))
        || matches!(e, ScalarExpr::Const(v) if *v == 0.0 || *v == 1.0)
}

// ===========================================================================
// Value-numbered DAG (derived from the authored `ScalarExpr` tree)
// ===========================================================================

/// Dense-arena node index into an [`ExprDag`].
pub type NodeId = u32;

/// A node of a value-numbered op-DAG: the [`ScalarExpr`] op shape, but with
/// children referenced by [`NodeId`] instead of `Box`, so a value reachable by
/// two paths is stored — and emitted — once. Built by [`ExprDag::from_expr`].
#[derive(Clone, Debug, PartialEq)]
pub enum DagNode {
    /// Input operand `i` at the current coordinate. (Leaf.)
    Input(u8),
    /// Compile-time scalar constant. (Leaf.)
    Const(f64),
    /// Runtime scalar parameter `p{i}`. (Leaf.)
    Param(u8),
    /// Per-row reduced scalar from [`Access::RowReduce`] stage `i`. (Leaf.)
    Reduced(u8),
    /// Output coordinate along axis `axis` ([`ScalarExpr::Coord`]). (Leaf.)
    Coord(u8),
    /// Exact integer output coordinate ([`ScalarExpr::CoordInt`]). (Leaf.)
    CoordInt(u8, ElementKind),
    /// Exact integer constant ([`ScalarExpr::ConstInt`]). (Leaf.)
    ConstInt(i128, ElementKind),
    /// Sum of two nodes.
    Add(NodeId, NodeId),
    /// Difference of two nodes.
    Sub(NodeId, NodeId),
    /// Product of two nodes.
    Mul(NodeId, NodeId),
    /// Quotient of two nodes.
    Div(NodeId, NodeId),
    /// A unary op over one node.
    Unary(UnaryOp, NodeId),
    /// A non-infix binary op over two nodes.
    Binary(BinaryOp, NodeId, NodeId),
    /// Bitwise ternary select over three nodes — `(cond, a, b)`, the first
    /// 3-child node ([`ScalarExpr::Select`]). Non-leaf: a shared select hoists
    /// to a `tmp` like any interior (both arms then evaluate eagerly —
    /// value-identical for the pure IR expressions arms are, no GPU traps).
    Select(NodeId, NodeId, NodeId),
    /// Fused multiply-add over three nodes — `(a, b, c)` = `a*b + c`, one
    /// rounding ([`ScalarExpr::Fma`]). Positional like `Select`: never reordered.
    Fma(NodeId, NodeId, NodeId),
    /// [`ScalarExpr::IntOp3`].
    IntOp3(IntOp3, NodeId, NodeId, NodeId),
    /// Value conversion of one node ([`ScalarExpr::Cast`]).
    Cast(NodeId, CastSpec),
    /// Bit reinterpretation of one node ([`ScalarExpr::Bitcast`]).
    Bitcast(NodeId, ElementKind),
    /// A qualified operation ([`ScalarExpr::Qualified`]); the id is the wrapped
    /// operation's node, whose operands the lowering reads directly.
    Qualified(NodeId, Numerics),
    /// A packed value of the listed lane nodes ([`ScalarExpr::Pack`]).
    Pack(Vec<NodeId>),
    /// Lane `.1` of a packed node ([`ScalarExpr::Extract`]).
    Extract(NodeId, u8),
    /// An aggregate of the listed field nodes ([`ScalarExpr::Aggregate`]).
    Aggregate(Vec<NodeId>),
    /// Field `.1` of an aggregate node ([`ScalarExpr::Field`]).
    Field(NodeId, u32),
    /// Packed reinterpretation of a scalar node ([`ScalarExpr::BitcastPacked`]).
    BitcastPacked(NodeId, ElementKind, u8),
    /// A kernel-layer local read ([`ScalarExpr::Local`]). (Leaf.)
    Local(u32),
    /// A kernel-layer execution id ([`ScalarExpr::Exec`]). (Leaf.)
    Exec(crate::exec::ExecId),
}

impl DagNode {
    /// `true` for a source leaf (`Input`/`Const`/`Param`/`Reduced`/`Coord`) — a
    /// value with no children. Leaves are never hoisted to a `tmp` (a leaf
    /// reference is free); only shared *interior* nodes are.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        matches!(
            self,
            DagNode::Input(_)
                | DagNode::Const(_)
                | DagNode::Param(_)
                | DagNode::Reduced(_)
                | DagNode::Coord(_)
                | DagNode::CoordInt(..)
                | DagNode::ConstInt(..)
        )
    }
}

/// A value-numbered op-DAG: nodes stored once (index == [`NodeId`]), children by
/// id, with a per-node **consumer count** (how many edges reference the node).
///
/// Built from a [`ScalarExpr`] tree by [`ExprDag::from_expr`] via hash-consing:
/// structurally-equal subtrees collapse to one node, so the diamond
/// `Add(Mul(x,y), Mul(x,y))` stores one `Mul` with `consumers == 2` instead of
/// two. Two consumer notions must be kept distinct (design doc §5.3):
///
/// 1. **Intra-body sharing** — [`ExprDag::consumers`], the edge count *inside this
///    op body*. `> 1` on a non-leaf ⇒ the emitter hoists it to a named `tmp` so a
///    shared interior is computed once (killing the tree emitter's `O(2^depth)`
///    blow-up). Always Baracuda-internal and safe.
/// 2. **FKC cross-region `consumers:`** — a *different*, fusion-safety notion (does
///    the value escape the fused region?) that only the seam sets; an AOT body is
///    the whole region, so a non-root interior stays externally sole-consumer.
///    This type carries only notion (1).
///
/// `Const` is interned by `f64::to_bits()` (NaN-safe by bits), mirroring the
/// e-graph in [`mod@crate::optimize`]. A `Reduced`/`Param` leaf interns once but is
/// never merged with a structurally different node, so the RowReduce per-row-leaf
/// invariant holds for free (a leaf has no children to fold across rows).
#[derive(Clone, Debug)]
pub struct ExprDag {
    nodes: Vec<DagNode>,
    consumers: Vec<u32>,
    root: NodeId,
    /// One output root per body — `[root]` for the single-body [`Self::from_expr`],
    /// one entry per output body for the multi-output [`Self::from_exprs`]. Because
    /// every body is interned into this SAME arena, a subexpression shared across
    /// bodies collapses to one node (its `consumers` count reflects the cross-body
    /// edges) — the cross-body CSE the multi-output emitter lowers once.
    roots: Vec<NodeId>,
}

impl ExprDag {
    /// Hash-cons a [`ScalarExpr`] tree into a value-numbered DAG.
    #[must_use]
    pub fn from_expr(e: &ScalarExpr) -> ExprDag {
        let mut b = DagBuilder {
            nodes: Vec::new(),
            consumers: Vec::new(),
            memo: HashMap::new(),
        };
        let root = b.intern(e);
        ExprDag {
            nodes: b.nodes,
            consumers: b.consumers,
            root,
            roots: vec![root],
        }
    }

    /// Hash-cons **several** [`ScalarExpr`] bodies into ONE value-numbered DAG,
    /// interning across bodies so a subexpression shared between outputs collapses
    /// to a single node — the cross-body CSE that makes a multi-output kernel load
    /// `dy` once and compute a shared interior once, then store to N outputs
    /// ([`OpDef::elementwise_multi`]). Returns the roots in body order via
    /// [`Self::roots`]; `root()` is `roots[0]` (output 0) for API compatibility.
    ///
    /// Order-of-composition note (pinned): the optimizer ([`mod@crate::optimize`])
    /// simplifies a single `ScalarExpr`, so a multi-output op is optimized
    /// **per body first, THEN interned here** — the interning is what preserves the
    /// cross-body sharing, and running it after per-body optimization keeps both
    /// the correctness (each body simplified independently) and the sharing
    /// (structurally-equal simplified subtrees still hash-cons to one node).
    ///
    /// # Panics
    /// If `exprs` is empty (a DAG needs at least one root).
    #[must_use]
    pub fn from_exprs(exprs: &[&ScalarExpr]) -> ExprDag {
        assert!(
            !exprs.is_empty(),
            "ExprDag::from_exprs: needs at least one body"
        );
        let mut b = DagBuilder {
            nodes: Vec::new(),
            consumers: Vec::new(),
            memo: HashMap::new(),
        };
        let roots: Vec<NodeId> = exprs.iter().map(|e| b.intern(e)).collect();
        ExprDag {
            nodes: b.nodes,
            consumers: b.consumers,
            root: roots[0],
            roots,
        }
    }

    /// The output node of body 0 (the value output 0 computes). For a
    /// single-body DAG this is *the* output; for a multi-output DAG see
    /// [`Self::roots`].
    #[must_use]
    pub fn root(&self) -> NodeId {
        self.root
    }

    /// The output root of every body, in body order (`[root()]` for a single-body
    /// DAG). The multi-output emitter lowers each, sharing one hoisted prelude.
    #[must_use]
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// The node at `id`.
    #[must_use]
    pub fn node(&self, id: NodeId) -> &DagNode {
        &self.nodes[id as usize]
    }

    /// How many edges reference `id` inside this body (intra-body sharing, notion
    /// (1) in the type docs). `> 1` on a non-leaf ⇒ the emitter hoists it.
    #[must_use]
    pub fn consumers(&self, id: NodeId) -> u32 {
        self.consumers[id as usize]
    }

    /// Number of distinct nodes (a shared subtree counts once).
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// `true` if the DAG has no nodes (never, for a well-formed expr).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Reconstruct a [`ScalarExpr`] tree by inlining every node (a shared node
    /// re-expands to duplicated subtrees). Semantics-preserving — used to test
    /// that interning is a value-identity, not for emission.
    #[must_use]
    pub fn to_expr(&self) -> ScalarExpr {
        self.rebuild(self.root)
    }

    /// The [`ScalarExpr`] subtree rooted at node `id` (the typed lowering walk uses
    /// it to infer an operand's type).
    pub(crate) fn node_expr(&self, id: NodeId) -> ScalarExpr {
        self.rebuild(id)
    }

    fn rebuild(&self, id: NodeId) -> ScalarExpr {
        match self.nodes[id as usize] {
            DagNode::Input(i) => ScalarExpr::Input(i),
            DagNode::Const(v) => ScalarExpr::Const(v),
            DagNode::Param(i) => ScalarExpr::Param(i),
            DagNode::Reduced(i) => ScalarExpr::Reduced(i),
            DagNode::Coord(d) => ScalarExpr::Coord(d),
            DagNode::CoordInt(d, t) => ScalarExpr::CoordInt(d, t),
            DagNode::ConstInt(v, t) => ScalarExpr::ConstInt(v, t),
            DagNode::Local(i) => ScalarExpr::Local(i),
            DagNode::Exec(id) => ScalarExpr::Exec(id),
            DagNode::Add(a, b) => {
                ScalarExpr::Add(Box::new(self.rebuild(a)), Box::new(self.rebuild(b)))
            }
            DagNode::Sub(a, b) => {
                ScalarExpr::Sub(Box::new(self.rebuild(a)), Box::new(self.rebuild(b)))
            }
            DagNode::Mul(a, b) => {
                ScalarExpr::Mul(Box::new(self.rebuild(a)), Box::new(self.rebuild(b)))
            }
            DagNode::Div(a, b) => {
                ScalarExpr::Div(Box::new(self.rebuild(a)), Box::new(self.rebuild(b)))
            }
            DagNode::Unary(op, x) => ScalarExpr::Unary(op, Box::new(self.rebuild(x))),
            DagNode::Binary(op, a, b) => {
                ScalarExpr::Binary(op, Box::new(self.rebuild(a)), Box::new(self.rebuild(b)))
            }
            DagNode::Select(c, a, b) => ScalarExpr::Select(
                Box::new(self.rebuild(c)),
                Box::new(self.rebuild(a)),
                Box::new(self.rebuild(b)),
            ),
            DagNode::IntOp3(op, a, b, c) => ScalarExpr::IntOp3(
                op,
                Box::new(self.rebuild(a)),
                Box::new(self.rebuild(b)),
                Box::new(self.rebuild(c)),
            ),
            DagNode::Fma(a, b, c) => ScalarExpr::Fma(
                Box::new(self.rebuild(a)),
                Box::new(self.rebuild(b)),
                Box::new(self.rebuild(c)),
            ),
            DagNode::Cast(x, spec) => ScalarExpr::Cast(Box::new(self.rebuild(x)), spec),
            DagNode::Bitcast(x, to) => ScalarExpr::Bitcast(Box::new(self.rebuild(x)), to),
            DagNode::Qualified(x, n) => ScalarExpr::Qualified(Box::new(self.rebuild(x)), n),
            DagNode::Aggregate(ref xs) => {
                ScalarExpr::Aggregate(xs.iter().map(|&x| self.rebuild(x)).collect())
            }
            DagNode::Field(x, i) => ScalarExpr::Field(Box::new(self.rebuild(x)), i),
            DagNode::Pack(ref xs) => {
                ScalarExpr::Pack(xs.iter().map(|&x| self.rebuild(x)).collect())
            }
            DagNode::Extract(x, i) => ScalarExpr::Extract(Box::new(self.rebuild(x)), i),
            DagNode::BitcastPacked(x, e, n) => {
                ScalarExpr::BitcastPacked(Box::new(self.rebuild(x)), e, n)
            }
        }
    }
}

/// Hashable interning key — `Const` folded to bits so NaN / ±0 intern by identity
/// (a bare `f64` is neither `Eq` nor `Hash`).
#[derive(Clone, PartialEq, Eq, Hash)]
enum DagKey {
    Input(u8),
    ConstBits(u64),
    Param(u8),
    Reduced(u8),
    Coord(u8),
    CoordInt(u8, ElementKind),
    ConstInt(i128, ElementKind),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Unary(UnaryOp, NodeId),
    Binary(BinaryOp, NodeId, NodeId),
    /// 3-child select key — hash-conses like any node (strictly positional:
    /// `(cond, a, b)` is never reordered, so no two orderings ever merge).
    Select(NodeId, NodeId, NodeId),
    /// 3-child fused multiply-add key; strictly positional like `Select`.
    Fma(NodeId, NodeId, NodeId),
    IntOp3(IntOp3, NodeId, NodeId, NodeId),
    Cast(NodeId, CastSpec),
    Bitcast(NodeId, ElementKind),
    Qualified(NodeId, Numerics),
    Pack(Vec<NodeId>),
    Extract(NodeId, u8),
    Aggregate(Vec<NodeId>),
    Field(NodeId, u32),
    BitcastPacked(NodeId, ElementKind, u8),
    Local(u32),
    Exec(crate::exec::ExecId),
}

impl DagKey {
    fn of(n: &DagNode) -> DagKey {
        match *n {
            DagNode::Pack(ref xs) => DagKey::Pack(xs.clone()),
            DagNode::Extract(x, i) => DagKey::Extract(x, i),
            DagNode::Aggregate(ref xs) => DagKey::Aggregate(xs.clone()),
            DagNode::Field(x, i) => DagKey::Field(x, i),
            DagNode::BitcastPacked(x, e, n) => DagKey::BitcastPacked(x, e, n),
            DagNode::Input(i) => DagKey::Input(i),
            DagNode::Const(v) => DagKey::ConstBits(v.to_bits()),
            DagNode::Param(i) => DagKey::Param(i),
            DagNode::Reduced(i) => DagKey::Reduced(i),
            DagNode::Coord(d) => DagKey::Coord(d),
            DagNode::CoordInt(d, t) => DagKey::CoordInt(d, t),
            DagNode::ConstInt(v, t) => DagKey::ConstInt(v, t),
            DagNode::Local(i) => DagKey::Local(i),
            DagNode::Exec(id) => DagKey::Exec(id),
            DagNode::Add(a, b) => DagKey::Add(a, b),
            DagNode::Sub(a, b) => DagKey::Sub(a, b),
            DagNode::Mul(a, b) => DagKey::Mul(a, b),
            DagNode::Div(a, b) => DagKey::Div(a, b),
            DagNode::Unary(op, x) => DagKey::Unary(op, x),
            DagNode::Binary(op, a, b) => DagKey::Binary(op, a, b),
            DagNode::Select(c, a, b) => DagKey::Select(c, a, b),
            DagNode::Fma(a, b, c) => DagKey::Fma(a, b, c),
            DagNode::IntOp3(op, a, b, c) => DagKey::IntOp3(op, a, b, c),
            DagNode::Cast(x, spec) => DagKey::Cast(x, spec),
            DagNode::Bitcast(x, to) => DagKey::Bitcast(x, to),
            DagNode::Qualified(x, n) => DagKey::Qualified(x, n),
        }
    }
}

struct DagBuilder {
    nodes: Vec<DagNode>,
    consumers: Vec<u32>,
    memo: HashMap<DagKey, NodeId>,
}

impl DagBuilder {
    fn intern(&mut self, e: &ScalarExpr) -> NodeId {
        let node = match e {
            ScalarExpr::Input(i) => DagNode::Input(*i),
            ScalarExpr::Const(v) => DagNode::Const(*v),
            ScalarExpr::Param(i) => DagNode::Param(*i),
            ScalarExpr::Reduced(i) => DagNode::Reduced(*i),
            ScalarExpr::Coord(d) => DagNode::Coord(*d),
            ScalarExpr::CoordInt(d, t) => DagNode::CoordInt(*d, *t),
            ScalarExpr::ConstInt(v, t) => DagNode::ConstInt(*v, *t),
            ScalarExpr::Local(i) => DagNode::Local(*i),
            ScalarExpr::Exec(id) => DagNode::Exec(*id),
            ScalarExpr::ExternPure { .. } => {
                panic!("an ExternPure is hoisted out of a kernel before any DAG is built")
            }
            ScalarExpr::Add(a, b) => DagNode::Add(self.intern(a), self.intern(b)),
            ScalarExpr::Sub(a, b) => DagNode::Sub(self.intern(a), self.intern(b)),
            ScalarExpr::Mul(a, b) => DagNode::Mul(self.intern(a), self.intern(b)),
            ScalarExpr::Div(a, b) => DagNode::Div(self.intern(a), self.intern(b)),
            ScalarExpr::Unary(op, x) => DagNode::Unary(*op, self.intern(x)),
            ScalarExpr::Binary(op, a, b) => DagNode::Binary(*op, self.intern(a), self.intern(b)),
            ScalarExpr::Select(c, a, b) => {
                DagNode::Select(self.intern(c), self.intern(a), self.intern(b))
            }
            ScalarExpr::Fma(a, b, c) => {
                DagNode::Fma(self.intern(a), self.intern(b), self.intern(c))
            }
            ScalarExpr::IntOp3(op, a, b, c) => {
                DagNode::IntOp3(*op, self.intern(a), self.intern(b), self.intern(c))
            }
            ScalarExpr::Cast(x, spec) => DagNode::Cast(self.intern(x), *spec),
            ScalarExpr::Bitcast(x, to) => DagNode::Bitcast(self.intern(x), *to),
            ScalarExpr::Qualified(x, n) => DagNode::Qualified(self.intern(x), *n),
            ScalarExpr::Pack(xs) => DagNode::Pack(xs.iter().map(|x| self.intern(x)).collect()),
            ScalarExpr::Aggregate(xs) => {
                DagNode::Aggregate(xs.iter().map(|x| self.intern(x)).collect())
            }
            ScalarExpr::Field(x, i) => DagNode::Field(self.intern(x), *i),
            ScalarExpr::Extract(x, i) => DagNode::Extract(self.intern(x), *i),
            ScalarExpr::BitcastPacked(x, e, n) => DagNode::BitcastPacked(self.intern(x), *e, *n),
        };
        self.hashcons(node)
    }

    /// Return the id for `node`, creating it if new. On creation, register each
    /// outgoing edge by bumping the referenced child's consumer count once — so a
    /// re-interned (memoized) parent never double-counts edges that already exist,
    /// and `Mul(a, a)` correctly counts `a` twice (same-parent-twice is a shared
    /// value).
    fn hashcons(&mut self, node: DagNode) -> NodeId {
        let key = DagKey::of(&node);
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        for child in node_children(&node) {
            self.consumers[child as usize] += 1;
        }
        let id = u32::try_from(self.nodes.len()).expect("DAG node count exceeds u32");
        self.nodes.push(node);
        self.consumers.push(0);
        self.memo.insert(key, id);
        id
    }
}

/// The child ids a node references, with multiplicity (`Mul(a, a)` → `[a, a]`).
pub(crate) fn node_children(n: &DagNode) -> Vec<NodeId> {
    match *n {
        DagNode::Input(_)
        | DagNode::Const(_)
        | DagNode::Param(_)
        | DagNode::Reduced(_)
        | DagNode::Coord(_)
        | DagNode::CoordInt(..)
        | DagNode::ConstInt(..)
        | DagNode::Local(..)
        | DagNode::Exec(..) => Vec::new(),
        DagNode::Unary(_, x)
        | DagNode::Cast(x, _)
        | DagNode::Bitcast(x, _)
        | DagNode::Extract(x, _)
        | DagNode::Field(x, _)
        | DagNode::BitcastPacked(x, ..)
        | DagNode::Qualified(x, _) => vec![x],
        DagNode::Pack(ref xs) | DagNode::Aggregate(ref xs) => xs.clone(),
        DagNode::Add(a, b)
        | DagNode::Sub(a, b)
        | DagNode::Mul(a, b)
        | DagNode::Div(a, b)
        | DagNode::Binary(_, a, b) => vec![a, b],
        DagNode::Select(c, a, b) => vec![c, a, b],
        DagNode::Fma(a, b, c) | DagNode::IntOp3(_, a, b, c) => vec![a, b, c],
    }
}

/// The associative combine of an [`Access::Reduction`]. The identity is implied
/// (`Sum`/`Mean` → 0; `Prod` → 1; `Max`/`Min` peel the first element, so no ±∞
/// literal — that keeps the emitted source header-light under nvrtc).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReduceOp {
    /// Sum over the reduced axis (`SumDim`).
    Sum,
    /// Arithmetic mean — `sum / extent` (`MeanDim`).
    Mean,
    /// Maximum — NaN-propagating (`torch.amax`).
    Max,
    /// Minimum — NaN-propagating (`torch.amin`).
    Min,
    /// Product over the reduced axis (increment 0e — `torch.prod`). Identity 1
    /// (`acc = 1; acc *= elem`), pass-through finalize (no Mean-style divisor).
    /// Semantics match the bespoke `reduce_prod_fp.cu` / `reduce_prod_int.cu`:
    /// f16/bf16 multiply through an f32 accumulator; f32/f16/bf16 fold in
    /// `float`, f64/f32-strict in `double`; `I32`/`I64` accumulate in the
    /// widened `long long` (the bespoke i64/u64 accumulator) and the store
    /// truncates back to the input width with wrap-on-overflow. Fuel has no
    /// `ProdReduce` `OpKind` yet (`fuel-cuda-backend/src/baracuda/reduce.rs`:
    /// "Prod … ship in baracuda but don't have matching Fuel `OpKind`s yet"),
    /// so a Prod reduction — like every reduction — emits no contract (honest
    /// miss, and reductions are not in the elementwise pattern vocabulary).
    Prod,
    /// Bitwise AND over the reduced axis (integers only). Identity: all bits set (`-1` as the signed
    /// type, `MAX` as the unsigned). A float input is a typed refusal (`UnsupportedReduceOp`).
    And,
    /// Bitwise OR over the reduced axis (integers only). Identity `0`.
    Or,
    /// Bitwise XOR over the reduced axis (integers only; Triton's `xor_sum`). Identity `0`.
    Xor,
    /// Maximum that **ignores NaN** (IEEE `maxNum`, CUDA `fmaxf`); a run of only NaN gives NaN.
    /// **Shape only (0.42.0):** refused with `UnsupportedReduceOp` until its semantics lands.
    MaxNum,
    /// Minimum that **ignores NaN** (IEEE `minNum`, CUDA `fminf`); a run of only NaN gives NaN.
    /// **Shape only (0.42.0):** refused with `UnsupportedReduceOp` until its semantics lands.
    MinNum,
    /// The **index** of the maximum (KISS-OPS-6.11-0007's order: NaN is the greatest value, ties go to the lower
    /// index): the first index of the extreme, so the first NaN's index when there is one. The index is the position in the row-major order of the reduced axes (one axis: that
    /// axis's coordinate; all axes: the flat index). The output is an `I64` (`out_dtype = Some(I64)`). Reduction only.
    ArgMax,
    /// The **index** of the minimum, by KISS-OPS-6.11-0007's order (NaN is the greatest value, ties go to the lower
    /// index): never a NaN while a non-NaN exists, and index `0` when every element is NaN. This differs from
    /// `torch.argmin`, which returns the NaN's index; it was that until 0.42.5, which was a defect against KISS.
    ArgMin,
}

/// Sort direction of an [`Access::RowSort`] (increment 8). Ascending places the
/// smallest key first; descending the largest. The NaN convention is PINNED
/// (PyTorch): NaN compares GREATER than every non-NaN, so ascending places the
/// NaN block last and descending places it first. `-0.0`/`+0.0` and NaN-vs-NaN
/// are key-ties, resolved by the (ascending) original index (stability).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SortOrder {
    /// Smallest key first (NaN block last).
    Asc,
    /// Largest key first (NaN block first).
    Desc,
}

/// Which buffers a row sort writes (increment 9 FUSED_ARGSORT). All three share
/// the SAME total order on `(key, original-index)` pairs, so the three outputs
/// are mutually consistent by construction; only the STORE differs.
///
/// - `Values` — a dtype-preserving RAW-BIT value permutation (today's
///   [`OpDef::row_sort`]); `out_dtype == None`, one output buffer.
/// - `Indices` — the `I32` sort permutation (today's [`OpDef::row_argsort`]);
///   `out_dtype == Some(I32)`, one output buffer. Caller precondition
///   `k <= 2^31 - 1` (the index cannot represent a position past it).
/// - `Both` — one kernel writes the value permutation to `out_val` AND the `I32`
///   index permutation to `out_idx` in a single launch (the fused
///   `(values, indices)` sort — bespoke's native one-kernel shape). `out_dtype ==
///   None` (output 0 = values, dtype-preserving; the I32 index is emitter-
///   hardwired off the entry-point symbol, not a per-operand dtype channel), the
///   key carries THREE operands `[in0, out_val, out_idx]`. Inherits argsort's
///   `k <= 2^31 - 1` cap (the I32 index output).
///
/// `body` stays `Input(0)` for all three; the index is a STRUCTURAL output (not a
/// [`ScalarExpr`] body), so it never rides `extra_out_bodies`, and `n_outputs()`
/// stays body-derived = 1 even for `Both` (the second buffer is owned locally by
/// this state + the 3-operand key, exactly as the emitter owns "argsort writes
/// index vs value" today).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SortOut {
    /// Values output (raw-bit permutation, dtype-preserving) — today's `row_sort`.
    Values,
    /// `I32` index output (the sort permutation) — today's `row_argsort`.
    Indices,
    /// Fused two-output: values to `out_val` AND `I32` indices to `out_idx`.
    Both,
}

/// Whether a row sort caps its output to a runtime top-`k_out` (increment 10
/// TOPK/BOTTOMK). ORTHOGONAL to [`SortOut`] (which buffers) — a capped sort still
/// independently writes Values / Indices / Both. `order` picks the direction:
/// `Desc` + `TopK` = top-k (largest first, torch.topk `largest=True`); `Asc` +
/// `TopK` = bottom-k (smallest first, `largest=False`). `Full` reproduces today's
/// sort byte-for-byte (single `k`, no store guard).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SortLimit {
    /// Sort the whole row; out extent == in extent (today's
    /// `row_sort`/`row_argsort`/`row_sort_indices`, single `long long k`).
    Full,
    /// Cap the output to a runtime `k_out <= k_in`: write only ranks `< k_out`
    /// (the top-`k_out` under `order`); out extent = `[batch, k_out]`. `k_out`
    /// rides a `long long` launch arg (the Window `(n_out, k_in, k_out)` ABI
    /// precedent); `k_out <= k_in` is a caller / on-device precondition (the
    /// structure key carries no numeric extent), on-device-validated by
    /// `initcheck` — the same trust tier as the bitonic `k <= 1024`. The
    /// index-writing states (`Indices`/`Both`) inherit argsort's `k_in <= 2^31-1`
    /// cap (the `I32` index).
    TopK,
}

/// Ergonomic builder handle wrapping a [`ScalarExpr`]. Overloads arithmetic so
/// op bodies read like math: `input(0) + input(1) * input(2)`.
#[derive(Clone, Debug)]
pub struct Expr(pub ScalarExpr);

/// The value of input operand `i` — the leaf of an op body expression.
#[must_use]
pub fn input(i: u8) -> Expr {
    Expr(ScalarExpr::Input(i))
}

/// The per-row reduced scalar from [`Access::RowReduce`] stage `i` (broadcast
/// across the row) — a leaf for fused-reduction epilogues (e.g.
/// `input(0) * (reduced(0) + konst(eps)).unary(UnaryOp::Rsqrt)` for RmsNorm).
#[must_use]
pub fn reduced(i: u8) -> Expr {
    Expr(ScalarExpr::Reduced(i))
}

/// The output element's coordinate along `axis` ([`ScalarExpr::Coord`]) as a
/// value in the compute dtype — the iota/coordinate leaf (increment 0d). E.g.
/// the main-diagonal triu mask is
/// `input(0) * coord(1).binary(BinaryOp::CmpGe, coord(0))`. f32/f64
/// Elementwise bodies only; see the [`ScalarExpr::Coord`] legality table.
#[must_use]
pub fn coord(axis: u8) -> Expr {
    Expr(ScalarExpr::Coord(axis))
}

/// The output element's coordinate along `axis` as an exact integer of type `t`
/// ([`ScalarExpr::CoordInt`]; `t` is `I32`, `I64` or `U32`).
#[must_use]
pub fn coord_int(axis: u8, t: ElementKind) -> Expr {
    Expr(ScalarExpr::CoordInt(axis, t))
}

/// A compile-time exact integer constant leaf of type `t` ([`ScalarExpr::ConstInt`]).
#[must_use]
pub fn konst_int(v: i128, t: ElementKind) -> Expr {
    Expr(ScalarExpr::ConstInt(v, t))
}

/// A compile-time scalar constant leaf (e.g. `input(0) * konst(0.5)`).
#[must_use]
pub fn konst(v: f64) -> Expr {
    Expr(ScalarExpr::Const(v))
}

/// A runtime scalar-parameter leaf — the op's `p{i}` launch argument
/// (e.g. `input(0) * param(0) + param(1)`).
#[must_use]
pub fn param(i: u8) -> Expr {
    Expr(ScalarExpr::Param(i))
}

impl std::ops::Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        Expr(ScalarExpr::Add(Box::new(self.0), Box::new(rhs.0)))
    }
}
impl std::ops::Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Expr) -> Expr {
        Expr(ScalarExpr::Sub(Box::new(self.0), Box::new(rhs.0)))
    }
}
impl std::ops::Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        Expr(ScalarExpr::Mul(Box::new(self.0), Box::new(rhs.0)))
    }
}
impl std::ops::Div for Expr {
    type Output = Expr;
    fn div(self, rhs: Expr) -> Expr {
        Expr(ScalarExpr::Div(Box::new(self.0), Box::new(rhs.0)))
    }
}

impl Expr {
    /// Apply a unary op to this expression (`expr.unary(UnaryOp::Relu)`).
    #[must_use]
    pub fn unary(self, op: UnaryOp) -> Expr {
        Expr(ScalarExpr::Unary(op, Box::new(self.0)))
    }
    /// ReLU `x < 0 ? 0 : x` — NaN-propagating, -0.0-preserving (torch.relu; NOT
    /// IEEE `fmax(x, 0)`, which scrubs NaN). See [`UnaryOp::Relu`].
    #[must_use]
    pub fn relu(self) -> Expr {
        self.unary(UnaryOp::Relu)
    }
    /// SiLU / swish `x·sigmoid(x)`.
    #[must_use]
    pub fn silu(self) -> Expr {
        self.unary(UnaryOp::Silu)
    }
    /// Exact (erf-based) GELU.
    #[must_use]
    pub fn gelu(self) -> Expr {
        self.unary(UnaryOp::Gelu)
    }
    /// Logistic sigmoid.
    #[must_use]
    pub fn sigmoid(self) -> Expr {
        self.unary(UnaryOp::Sigmoid)
    }
    /// Hyperbolic tangent.
    #[must_use]
    pub fn tanh(self) -> Expr {
        self.unary(UnaryOp::Tanh)
    }
    /// Natural exponential.
    #[must_use]
    pub fn exp(self) -> Expr {
        self.unary(UnaryOp::Exp)
    }
    /// Square root.
    #[must_use]
    pub fn sqrt(self) -> Expr {
        self.unary(UnaryOp::Sqrt)
    }
    /// Sine.
    #[must_use]
    pub fn sin(self) -> Expr {
        self.unary(UnaryOp::Sin)
    }
    /// Floor.
    #[must_use]
    pub fn floor(self) -> Expr {
        self.unary(UnaryOp::Floor)
    }

    /// Apply a non-infix binary op (`expr.binary(BinaryOp::Max, rhs)`).
    #[must_use]
    pub fn binary(self, op: BinaryOp, rhs: Expr) -> Expr {
        Expr(ScalarExpr::Binary(op, Box::new(self.0), Box::new(rhs.0)))
    }
    /// Elementwise maximum.
    #[must_use]
    pub fn max(self, rhs: Expr) -> Expr {
        self.binary(BinaryOp::Max, rhs)
    }
    /// Elementwise minimum.
    #[must_use]
    pub fn min(self, rhs: Expr) -> Expr {
        self.binary(BinaryOp::Min, rhs)
    }
    /// Power `aᵇ`.
    #[must_use]
    pub fn pow(self, rhs: Expr) -> Expr {
        self.binary(BinaryOp::Pow, rhs)
    }

    /// Bitwise ternary select with `self` as the condition:
    /// `cond.select(a, b)` = `if cond != 0 { a } else { b }` — operand order
    /// `(cond, a, b)`, Fuel's `Where` order ([`ScalarExpr::Select`]). The
    /// chosen arm's bits move untouched (a pick, not arithmetic) — e.g. the
    /// bit-exact triu is
    /// `coord(1).binary(BinaryOp::CmpGe, coord(0) + konst(k)).select(input(0), konst(0.0))`,
    /// NOT the mask-multiply `input(0) * cond` (which stores `-0.0` for a
    /// masked negative).
    #[must_use]
    pub fn select(self, a: Expr, b: Expr) -> Expr {
        Expr(ScalarExpr::Select(
            Box::new(self.0),
            Box::new(a.0),
            Box::new(b.0),
        ))
    }

    /// Fused multiply-add with `self` as the first factor:
    /// `a.fma(b, c)` = `a * b + c` with a single rounding ([`ScalarExpr::Fma`]).
    #[must_use]
    pub fn fma(self, b: Expr, c: Expr) -> Expr {
        Expr(ScalarExpr::Fma(
            Box::new(self.0),
            Box::new(b.0),
            Box::new(c.0),
        ))
    }

    /// Convert this value to `to` ([`ScalarExpr::Cast`]) with the given rounding and
    /// saturation.
    #[must_use]
    pub fn cast(self, to: ElementKind, round: RoundMode, sat: Saturation) -> Expr {
        Expr(ScalarExpr::Cast(
            Box::new(self.0),
            CastSpec { to, round, sat },
        ))
    }

    /// Reinterpret this value's bits as `to` ([`ScalarExpr::Bitcast`]).
    #[must_use]
    pub fn bitcast(self, to: ElementKind) -> Expr {
        Expr(ScalarExpr::Bitcast(Box::new(self.0), to))
    }

    /// Evaluate this operation under `n` ([`ScalarExpr::Qualified`]). `self` must be
    /// an operation [`QualOp::of`] accepts; the plan gate refuses anything else.
    #[must_use]
    pub fn qualified(self, n: Numerics) -> Expr {
        Expr(ScalarExpr::Qualified(Box::new(self.0), n))
    }

    /// [`Expr::qualified`] with only the rounding mode set.
    #[must_use]
    pub fn rounded(self, round: RoundMode) -> Expr {
        self.qualified(Numerics {
            round,
            ..Numerics::default()
        })
    }

    /// [`Expr::qualified`] with flush-to-zero set.
    #[must_use]
    pub fn ftz(self) -> Expr {
        self.qualified(Numerics {
            ftz: true,
            ..Numerics::default()
        })
    }

    /// [`Expr::qualified`] with the approximate-form licence set.
    #[must_use]
    pub fn approx(self) -> Expr {
        self.qualified(Numerics {
            approx: true,
            ..Numerics::default()
        })
    }
}

/// One reduction stage of an [`Access::RowReduce`]: fold `pre` (the per-element
/// pre-reduction expression) over the last axis with `op`. Stage `i` produces the
/// scalar [`ScalarExpr::Reduced`]`(i)`; its `pre` may reference `Reduced(j)` for
/// `j < i` (e.g. Softmax's exp-sum stage reads the row max from stage 0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReduceStage {
    /// Per-element expression reduced along the last axis (`Input`/`Const`/`Param`
    /// and earlier-stage `Reduced(j)`).
    pub pre: ScalarExpr,
    /// The associative combine.
    pub op: ReduceOp,
}

/// Iteration / access pattern of an op — tells the emitter the loop-nest shape
/// and which schedules are legal.
///
/// `#[non_exhaustive]`: windowed/stencil and gather patterns are still the growth
/// path; arbitrary/multiple reduction axes, strided-input reductions, and keepdim
/// layout extend [`Access::Reduction`] later. Out-of-crate backends (CUDA lives in
/// the sibling `baracuda-cuda-emit`) match with a trailing wildcard arm, so adding
/// a variant is a minor-version change — a new pattern declines at the backend's
/// `_` arm rather than breaking every downstream compile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Access {
    /// Output coordinate equals input coordinate (a per-element map).
    Elementwise,
    /// Reduce the axes in `axes` with `op`: each output element is `op` folded
    /// over the reduced axes' run of `body` values. `axes == AxisMask::EMPTY` is
    /// the legacy sentinel for the **last (contiguous, trailing) axis** — the
    /// `MeanDim`/`SumDim` core of RmsNorm/Softmax that `OpDef::reduction` builds.
    /// A non-empty mask names arbitrary outer/middle/multiple reduced axes, and
    /// `keepdim` selects whether the reduced axes collapse (rank drops) or stay
    /// size-1 (broadcast-back). The IR *represents* all of these; the emitter
    /// generalizes past the contiguous-last-axis fast path in a follow-up (item
    /// 03 step 3), and integer accumulation is item 04.
    Reduction {
        /// The associative combine (+ implied identity).
        op: ReduceOp,
        /// Canonical reduced-axis set (bit `i` ⇒ axis `i`). `AxisMask::EMPTY` ⇒
        /// the legacy last-axis default (`OpDef::reduction` preserves this).
        #[serde(with = "crate::text::axis")]
        axes: AxisMask,
        /// Keep reduced axes as size-1 (broadcast-back) vs. collapse them.
        keepdim: bool,
        /// **Fused post-expression / epilogue** (increment 0e), applied to the
        /// finalized fold result before the store. Mirrors the `Contraction`
        /// epilogue convention: it references the reduced result as
        /// [`ScalarExpr::Reduced`]`(0)` and MAY reference `Const`/`Param`, but
        /// NOT `Input` (the reduced axis is gone — an `Input` at the output
        /// coordinate is a different, ambiguous thing; rejected at
        /// `plan::assert_valid_reduction_post`) nor `Coord` (reduction-class,
        /// Elementwise-only). The default is the identity `Reduced(0)`
        /// (`OpDef::reduction`/`reduction_axes` set this), so every existing
        /// reduction emits byte-identically. **Ordering vs. Mean (pinned):** the
        /// post sees the POST-Mean value — `Mean` divides first, then the post
        /// applies to the mean (the natural "finalize" semantics). Unlocks
        /// `norm2 = Sqrt(Sum(Sqr(x)))`, logsumexp-finalize, dot-with-scale, and
        /// the boolean/count hetero-out reductions (via a `Cmp*` post + a `U8`
        /// `out_dtype`). The post lowers through the SAME accumulator-width
        /// scalar-expr emitter as the fold body, so all 0a–0d vocabulary
        /// composes in it.
        post: ScalarExpr,
        /// **Accumulator policy** (the sk4 seam — see [`ReductionAccum`]). Default
        /// [`ReductionAccum::Auto`] defers to the emitter's current hardcoded
        /// widen policy, so every existing reduction is byte-identical; the field
        /// reserves the sk4 non-contraction (accumulator-dtype/math-precision)
        /// coordinate slot so the cosigned schema is not a breaking field add.
        accum: ReductionAccum,
    },
    /// Fused **reduce → broadcast → elementwise** over the contiguous last axis:
    /// the `stages` fold per-row reduced scalars (`Reduced(0..n)`), then `epilogue`
    /// (which may read those scalars and the `Input`s) is the per-element,
    /// full-width output. RmsNorm (1 stage) and Softmax (2 stages) are instances —
    /// one block per row, no hand-written per-op CUDA. v1: single input,
    /// float-dtype, contiguous; per-column weight/bias (LayerNorm) is a follow-up.
    RowReduce {
        /// Ordered reduction stages; stage `i` produces `Reduced(i)`.
        stages: Vec<ReduceStage>,
        /// Per-element output expression (references `Input`s + `Reduced(0..n)`).
        epilogue: ScalarExpr,
    },
    /// Batched **contraction** (the terminal ORDER-3 node; item-10 spike):
    /// `out[m,n] = epilogue( Σ_k lhs[m,k] · rhs[k,n] )`. One contracted axis
    /// group (K), free axes M (input 0) and N (input 1) — the K-fold is fused
    /// with TWO free axes, which neither [`Access::Reduction`] (one free axis)
    /// nor [`Access::RowReduce`] (row-broadcast, no second free axis) can
    /// express. The K-accumulator reaches the epilogue as the `Reduced(0)` leaf
    /// (the same bridge `RowReduce` uses — the item-02 "contraction producer"
    /// hook in its v1 form). Today: single-K dense, optional batch axes
    /// (`ContractionAxes::batched_matmul`), epilogue over `Reduced(0)` only;
    /// transposes and fused bias inputs are the node's growth axes (see
    /// `docs/ir-union-design.md` I7/I9).
    Contraction {
        /// Per-operand axis roles (the AxisRole vocabulary, wired here per the
        /// item-10 spike / `baracuda:docs/design/axis-role-vocabulary.md`).
        axes: ContractionAxes,
        /// K-accumulation policy.
        accum: AccumSpec,
        /// Per-output-element epilogue over the K-sum (`Reduced(0)`).
        epilogue: ScalarExpr,
    },
    /// **Prefix scan** along a single axis with a monoid combine (increment 6):
    /// `out[.., j] = op_folded( pre(in[.., 0..=j]) )` (inclusive) — a
    /// cumsum/cumprod/cummax/cummin. Unlike [`Access::Reduction`] (one output per
    /// row) the scan produces a **full-width** output: a running prefix that varies
    /// with `j`. v1 monoids are `Sum | Prod | Max | Min` on the innermost
    /// (contiguous) axis; the index-carrying cummax/cummin backward pair and
    /// `LogCumsumExp` (non-monoid) are DEFERRED.
    Scan {
        /// The associative monoid combine (reuses [`ReduceOp`]; `Mean` is a running
        /// mean, float only, admitted since 0.42.10 as an Unpopped extension, not KISS: ThinkersJournal/KISS#766).
        op: ReduceOp,
        /// The scanned axis. v1 asserts `axis == rank - 1` (innermost, contiguous).
        axis: u8,
        /// Walk the axis descending (`reverse` scan) instead of ascending.
        reverse: bool,
        /// **Exclusive** scan: output position `j` holds the fold of the elements
        /// STRICTLY before `j` (the first visited position holds the monoid
        /// identity). The default (`false`) is the inclusive scan.
        exclusive: bool,
        /// Per-element **pre-map** applied to each input element before it enters
        /// the fold (identity default = `ScalarExpr::Input(0)`).
        pre: ScalarExpr,
        /// Per-element **epilogue** applied to the running prefix after the combine
        /// (identity default = `ScalarExpr::Reduced(0)`, carrying the scan result
        /// unchanged — the running prefix reaches it as the `Reduced(0)` leaf, the
        /// same bridge `RowReduce`/`Contraction` epilogues use).
        post: ScalarExpr,
    },
    /// **Sliding-window reduction** along a single axis (increment 7) — the
    /// POOLING family (`max_pool`/`avg_pool`, plus the free `min_pool`/`sum_pool`
    /// the same monoid machinery yields). Structurally a cousin of
    /// [`Access::Reduction`], but the fold runs over a **sliding local
    /// neighborhood** of `size` taps rather than a whole axis, and the output axis
    /// is **DOWNSAMPLED**: `out_len = floor((in_len + pad_lo + pad_hi -
    /// dilation*(size-1) - 1)/stride) + 1`. Not a [`View`] (a view is a 1:1
    /// coordinate remap — one read per output); a window is a MULTI-TAP access
    /// (`size` reads per output) with a different output extent.
    ///
    /// For output coord `o` the window taps input position
    /// `p = o*stride - pad_lo + k*dilation` for `k in 0..size`. A tap with
    /// `p ∉ [0, in_len)` is **out of bounds**: it is SKIPPED for `Max`/`Min`
    /// (padding never wins), contributes the additive identity `0` for `Sum`, and
    /// for `Mean` (avg_pool) is excluded from the sum and — per
    /// `count_include_pad` — from the divisor (`false`: divide by the valid-tap
    /// count; `true`: divide by `size`). NaN propagates through `Max`/`Min` via the
    /// `v != v` probe (the same rule as [`Access::Scan`]/[`Access::Reduction`]).
    ///
    /// v1 scope (`plan::validate_window`): `axis == rank - 1` (innermost,
    /// contiguous); `op ∈ {Max, Min, Sum, Mean}` (`Prod` rejected — not a pool;
    /// `Mean` requires a float dtype — integer average rounds); `size`/`stride`/
    /// `dilation >= 1`; `2*pad_lo <= span` and `2*pad_hi <= span` where
    /// `span = dilation*(size-1)+1` (each edge window overlaps the input — the
    /// bespoke `pool1d` `pad*2 <= window` constraint, generalized to dilation).
    /// The `in_len → out_len` window arithmetic is a **runtime-launch-arg caller
    /// precondition** (the structure key abstracts numeric extents away, so it
    /// cannot be validated at plan time — the same trust level as RowReduce's
    /// `k`/`n_out`). Deferred: im2col (dimension EXPANSION), causal_conv1d (needs a
    /// weight operand → windowed contraction), interpolate/bilinear (Coord weights,
    /// 2-D), N-D / multi-axis windows, and overlap-backward (rides atomics /
    /// gather-sum).
    Window {
        /// The window combine (reuses [`ReduceOp`]). `Mean` = avg_pool (fold as a
        /// sum, then divide by the count per `count_include_pad`); `Sum` = sum_pool;
        /// `Max`/`Min` = max/min pool. `Prod` is rejected at `plan::validate_window`.
        op: ReduceOp,
        /// The pooled axis. v1 asserts `axis == rank - 1` (innermost, contiguous).
        axis: u8,
        /// Window length in taps (`>= 1`).
        size: u8,
        /// Output downsampling stride (`>= 1`).
        stride: u8,
        /// Inter-tap dilation (`>= 1`; `1` = dense taps).
        dilation: u8,
        /// Zero-/skip padding before the axis (low side).
        pad_lo: u8,
        /// Zero-/skip padding after the axis (high side).
        pad_hi: u8,
        /// **Mean only**: divide by `size` (`true`, count padding in the divisor —
        /// the TensorFlow / `count_include_pad=True` convention) vs. by the
        /// valid-tap count (`false` — the PyTorch avg_pool default). Ignored by
        /// `Max`/`Min`/`Sum` (padding is skipped / contributes the identity there).
        count_include_pad: bool,
        /// Per-tap **pre-map** applied to each in-bounds input tap before it enters
        /// the fold (identity default = `ScalarExpr::Input(0)`). Reads inputs only
        /// (no running result exists yet) — a `Reduced` leaf is rejected.
        pre: ScalarExpr,
        /// Per-output **epilogue** applied to the finalized window result, which it
        /// references as the single `Reduced(0)` leaf (identity default =
        /// `ScalarExpr::Reduced(0)`) — the same bridge `Scan`/`RowReduce`/
        /// `Contraction` epilogues use.
        post: ScalarExpr,
    },
    /// **Row sort / argsort** along the innermost (contiguous) axis (increment
    /// 8) — the `sort`/`argsort`/`msort` family. Each output row is a permutation
    /// of its input row under a total order on `(key, original-index)` pairs
    /// (index tie-break ⇒ every pair is distinct ⇒ a UNIQUE sorted sequence, so
    /// the result is deterministic, algorithm-independent, and stable = ascending
    /// original index within equal keys). NOT a [`View`] (a permutation is
    /// data-dependent, not a fixed coordinate remap) and NOT a [`Access::Scan`]
    /// (no running prefix; the whole row is reordered).
    ///
    /// The [`SortOut`] state selects which buffer(s) this variant writes — all
    /// three share the same total order, so the outputs are mutually consistent by
    /// construction: [`OpDef::row_sort`] (`out = Values`, dtype-preserving values)
    /// and [`OpDef::row_argsort`] (`out = Indices`, `I32` index output via the
    /// single-output `out_dtype` precedent) are the two single-output ops;
    /// [`OpDef::row_sort_indices`] (`out = Both`) is the fused increment-9 kernel
    /// that writes BOTH the value permutation AND the `I32` index permutation in
    /// one launch (bespoke's native one-kernel shape — no double-sort).
    ///
    /// NaN convention (PINNED, PyTorch): NaN compares GREATER than every non-NaN
    /// (asc ⇒ NaN block last, desc ⇒ NaN block first). NaN-vs-NaN and
    /// `-0.0`-vs-`+0.0` are key-ties resolved by index. The values writeback is a
    /// RAW-BIT permutation (it gathers original storage bytes), so NaN payloads
    /// and `-0.0` sign bits are preserved exactly (`memcmp`-checkable).
    ///
    /// v1 scope (`plan::validate_row_sort`): `stable == true` only (the emitter
    /// always pair-sorts, so stability is free — an unstable network would emit
    /// byte-identical code under a different symbol, dead keying); the innermost
    /// axis only; dtypes `F32|F32Strict|F64|F16|Bf16|I32|I64`. `topk`/`sparsemax`,
    /// hetero dual-output, non-inner axis, and `S8`/`U8` are deferred.
    RowSort {
        /// Ascending (smallest first) or descending (largest first). NaN orders
        /// GREATEST in both (asc ⇒ NaN last, desc ⇒ NaN first).
        order: SortOrder,
        /// v1 must be `true` (`plan::validate_row_sort` rejects `false`): the
        /// emitter always pair-sorts `(key, original-index)`, which is stable by
        /// construction. The field exists for a future faster unstable network.
        stable: bool,
        /// Which buffer(s) the sort writes: `Values` (raw-bit value permutation,
        /// `out_dtype = None`), `Indices` (the `I32` sort permutation, `out_dtype
        /// = Some(I32)`), or `Both` (the fused two-output kernel — values to
        /// `out_val`, `I32` indices to `out_idx`, `out_dtype = None`, a 3-operand
        /// key). See [`SortOut`].
        out: SortOut,
        /// Whether the output is capped to a runtime top-`k_out` (increment 10):
        /// `Full` = today's whole-row sort (byte-for-byte); `TopK` = write only the
        /// first `k_out` ranks under `order` (topk = `Desc`, bottomk = `Asc`), out
        /// extent `[batch, k_out]`, `k_out` a `long long` launch arg. ORTHOGONAL to
        /// `out`. See [`SortLimit`].
        limit: SortLimit,
    },
    /// **2-D im2col / unfold (increment 11)** — the conv-lowering workhorse
    /// (`Conv2d` = im2col then GEMM then reshape). A pure EXPANDING structured
    /// gather: each of the `kh*kw` window taps over a rank-4 `[N,C,H_in,W_in]` NCHW
    /// input becomes its OWN output cell, producing the column matrix
    /// `[N, C*kh*kw, oH*oW]` (Layout A — channel-major then tap, spatial row-major).
    /// The extent-INVERSE of [`Access::Window`] (which folds taps into one
    /// downsampled output); this expands them. NOT a [`View`] (1:1 remap) and NOT a
    /// data-dependent [`ReadIndex::Indexed`] gather — the source index is
    /// CLOSED-FORM from the loop coords.
    ///
    /// For output cell `(n, c, ki, kj, oh, ow)` (row = `c*kh*kw + ki*kw + kj`,
    /// col = `oh*oW + ow`) the source coord is
    /// `in_h = oh*stride.0 - pad_lo.0 + ki*dilation.0`,
    /// `in_w = ow*stride.1 - pad_lo.1 + kj*dilation.1`. A tap with
    /// `in_h` outside `[0,H_in)` or `in_w` outside `[0,W_in)` is OUT OF BOUNDS: it
    /// stores the op's typed ZERO (zero-pad convention, matching the bespoke
    /// `zero_of<T>()`). The copied value is RAW-BIT verbatim (no arithmetic) — every
    /// dtype is bit-exact, NaN payloads / -0 signs preserved.
    ///
    /// v1 scope (`plan::validate_im2col`): single input, rank-4 forward-dense
    /// contiguous NCHW; `groups == 1` (dense); output rank-3 `[N, C*kh*kw, oH*oW]`
    /// forward-dense contiguous; `kh,kw,stride.*,dilation.* >= 1`. The
    /// `(H_in,W_in) -> (oH,oW)` conv arithmetic is a **runtime-launch-arg caller
    /// precondition** (the key carries no extents — same tier as Window's
    /// `k_in`->`k_out`). Deferred: col2im/backward, 1-D/3-D, grouped conv, a per-tap
    /// `pre` map, and the im2col->GEMM->reshape `Conv2D` FUSION (the only
    /// advertisable path). See the increment-11 brief §7.
    Im2Col {
        /// `(kh, kw)` — window taps per spatial axis (compile-time literals).
        kernel: (u8, u8),
        /// `(stride_h, stride_w)` — output downsampling stride per axis (`>= 1`).
        stride: (u8, u8),
        /// `(pad_h, pad_w)` — zero-padding before the first element of each axis.
        /// It shifts every tap.
        pad_lo: (u8, u8),
        /// `(pad_h, pad_w)` — zero-padding after the last element of each axis.
        /// It enters the output extents only.
        pad_hi: (u8, u8),
        /// `(dilation_h, dilation_w)` — inter-tap dilation per axis (`>= 1`).
        dilation: (u8, u8),
    },
}

/// Per-axis role in a contraction — the `{Batch, FreeM, FreeN, ContractedK}`
/// projection of the unified AxisRole vocabulary (`axis-role-vocabulary.md`;
/// reductions carry the `{Reduced}` projection as `StructureKey::reduce_axes`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AxisRole {
    /// Shared, iterated, not summed (lhs & rhs & out). Used by
    /// `ContractionAxes::batched_matmul`.
    Batch,
    /// Free on the lhs → a row of the output.
    FreeM,
    /// Free on the rhs → a column of the output.
    FreeN,
    /// Shared and summed; absent from the output.
    ContractedK,
}

/// Which axis of each input plays which role. v1 pins the canonical dense
/// matmul assignment; the constructor exists so the vocabulary (not a bare
/// convention) is what the emitter and key read — general einsum role vectors
/// are the growth path without reshaping this type's consumers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractionAxes {
    /// Roles of input 0's axes, in axis order. The order is the operand's **major-ness** (union row CUDA 55): `[FreeM,
    /// ContractedK]` is a `[M,K]` operand, `[ContractedK, FreeM]` a `[K,M]` one, BLAS's transposed (`T`) form.
    pub lhs: Vec<AxisRole>,
    /// Roles of input 1's axes, in axis order.
    pub rhs: Vec<AxisRole>,
}

impl ContractionAxes {
    /// The canonical rank-2 matmul: `lhs [M,K]`, `rhs [K,N]`.
    #[must_use]
    pub fn matmul() -> Self {
        Self {
            lhs: vec![AxisRole::FreeM, AxisRole::ContractedK],
            rhs: vec![AxisRole::ContractedK, AxisRole::FreeN],
        }
    }

    /// The canonical rank-3 **batched** matmul: `lhs [B,M,K]`, `rhs [B,K,N]` →
    /// `[B,M,N]` — a stack of `B` independent [`Self::matmul`] cells sharing a
    /// leading `Batch` axis (the per-batch math is byte-identical to rank-2).
    #[must_use]
    pub fn batched_matmul() -> Self {
        Self {
            lhs: vec![AxisRole::Batch, AxisRole::FreeM, AxisRole::ContractedK],
            rhs: vec![AxisRole::Batch, AxisRole::ContractedK, AxisRole::FreeN],
        }
    }
}

/// K-accumulation policy for a contraction.
///
/// `#[non_exhaustive]`: this enum's own doc promises the tensor-core/TF32 policies
/// join as variants, and it is `Serialize`/`Deserialize` — so it is wire-capable
/// and *will* grow. It is never matched anywhere (only constructed, at the two
/// [`ContractionAxes`] sites), so unlike [`unpopped_vocab::EpilogueKind`] — which
/// is deliberately left open-coded precisely so a new variant breaks every
/// dispatcher — there is no match site that benefits from a build break here.
/// Reserving the room now keeps the tensor-core work a minor version.
///
/// This is the same treatment [`ReductionAccum`] already carries for the sk4 seam;
/// the two were inconsistent.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AccumSpec {
    /// Accumulate in `float` (`double` for f64/f32-strict inputs) — the SIMT
    /// path, deterministic for a fixed schedule; the same widening discipline
    /// as [`Access::Reduction`]. Tensor-core/TF32 policies join as variants
    /// with honest contract flips (see the item-10 spike §5.3).
    WideFloat,
    /// A TF32 tensor-core model (an Unpopped extension, not KISS; `docs/accum-policies.md`): each input is rounded to
    /// TF32 (10 explicit mantissa bits, ties away from zero, as `cvt.rna.tf32.f32`), products are exact, and the
    /// accumulator is an `f32` that is rounded after every `k_step` contracted elements. `F32` operands only.
    Tf32 {
        /// Contracted elements per accumulator rounding (the atom's K; at least 1).
        k_step: u32,
    },
    /// 3xTF32: each input is split into a TF32 head and a TF32 remainder and the product is
    /// `hi*hi + hi*lo + lo*hi` (the `lo*lo` term is dropped), accumulated as for [`Self::Tf32`]. `F32` operands only.
    Tf32x3 {
        /// Contracted elements per accumulator rounding (at least 1).
        k_step: u32,
    },
    /// bf16x3: as [`Self::Tf32x3`] with the split taken to bf16 (8 significand bits, round to nearest even). `F32`
    /// operands only.
    Bf16x3 {
        /// Contracted elements per accumulator rounding (at least 1).
        k_step: u32,
    },
    /// bf16x6: each input is split into three bf16 parts (`x0 = bf16(x)`, `x1 = bf16(x - x0)`, `x2 = bf16(x - x0 - x1)`) and
    /// the product is the six terms `xi*yj` with `i + j <= 2`, accumulated as for [`Self::Tf32`]. `F32` operands only.
    Bf16x6 {
        /// Contracted elements per accumulator rounding (at least 1).
        k_step: u32,
    },
    /// An `f16` accumulator: products are exact and the accumulator is rounded to `f16` (nearest even) after every
    /// `k_step` contracted elements. `F16` operands only.
    F16Accum {
        /// Contracted elements per accumulator rounding (at least 1).
        k_step: u32,
    },
    /// An FP8 fast-accumulate model (U56; `docs/accum-policies.md`), stated as a **policy by its software-documented
    /// parameters, not as a claim about any chip**: CUTLASS's `mma_promotion_interval` and Triton's
    /// `max_num_imprecise_acc` are the two knobs its fast-accumulate kernels expose. `Fp8E4M3FN` or `Fp8E5M2` operands,
    /// exact products; an imprecise accumulator keeps `mantissa_bits` explicit mantissa bits (round to nearest even) and is
    /// rounded after every `k_step` contracted elements; every `promote_every` such steps (and at the end) it is added into
    /// an `f32` accumulator and cleared.
    Fp8FastAccum {
        /// Contracted elements per imprecise-accumulator rounding (the atom's K; at least 1).
        k_step: u32,
        /// Steps between promotions into the `f32` accumulator (CUTLASS's promotion interval; at least 1).
        promote_every: u32,
        /// Explicit mantissa bits the imprecise accumulator keeps (1 to 23; `f32` has 23).
        mantissa_bits: u8,
    },
    /// An integer tensor-core model (`mma ... s8/u8 ... s32`): `I8` or `U8` operands, exact products, an `i32`
    /// accumulator that wraps (two's complement). The result is the exact sum modulo 2^32, whatever the order. The op's
    /// `out_dtype` is `I32` and its epilogue is the identity (`Reduced(0)`).
    Int32,
    /// As [`Self::Int32`] with a saturating accumulator (PTX `.satfinite`): after every `k_step` contracted elements
    /// the accumulator is clamped into the `i32` range, so a later negative product can bring a saturated value down.
    Int32Sat {
        /// Contracted elements per accumulator clamp (the atom's K; at least 1).
        k_step: u32,
    },
    /// A packed weight with a shared scale per block of `block` contracted elements (I5, `docs/design-packed-weight-contraction.md`):
    /// `out[m,n] = sum over k of a[m,k] * (w[k,n] as f32) * scale[k / block, n]`, `Input(2)` being the `F32` scale sibling
    /// `[ceil(K / block), N]`. The product is formed in `f64` and the accumulator is rounded to `f32` after every element, in `K`
    /// order. `F32` activations, `I8` or `U8` weights, an identity epilogue, one `K` axis.
    BlockScaled {
        /// Contracted elements sharing one scale (at least 1).
        block: u32,
    },
}

/// Accumulator policy for a **non-contraction reduction** ([`Access::Reduction`])
/// — the **sk4 seam** (KISS-CLASSIFY §6.7-0012's parked forward-requirement).
///
/// Reserves the sk4 non-contraction (accumulator-dtype, math-precision-mode)
/// identity coordinate — `/`-delimited gem-symmetric on the wire, paired with the
/// MX element+scale, per the sk4 cosign (head `4ef5619`) — so the coordinated
/// schema slots into a struct-variant field that already exists, not a breaking
/// field addition. (`#[non_exhaustive]` on the enum does NOT protect struct-variant
/// FIELDS, so the field itself is reserved here now; the explicit acc/mp
/// coordinates land as [`ReductionAccum`] variants at the synchronized sk4 cut, not
/// before — hence the byte-visible value-setting is held.)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReductionAccum {
    /// The pre-sk4 default: DEFER to the emitter's current hardcoded accumulator
    /// policy (a float reduction widens to `f64` under the strict/precision-first
    /// discipline; an integer reduction long-accumulates). **Behavior-preserving**
    /// — a `Reduction` carrying `Auto` emits byte-identically to the pre-field
    /// generator and its FKC `accumulation_type:` line is unchanged.
    Auto,
}

/// How input operand `i` is read relative to the op's iteration space — a
/// structural (compile-time) layout fact the emitter folds into address math.
/// It is deliberately **not** part of [`ScalarExpr`] (per-coordinate *value*
/// math) and **not** an [`Access`] variant (a whole-op loop-nest change): a view
/// is a *per-operand read-through*, so it lives orthogonally on [`OpDef::views`].
/// That keeps the value-math walkers (optimizer/e-graph, `contract`, `pattern`)
/// untouched. `Identity` reads at the iteration coordinate (today's behavior);
/// the other variants let a fused op read an input *through* a layout change in
/// one pass, skipping a materialized `contiguize`/transpose copy (the §1 win).
///
/// v1 emits `Transpose` (= rank-2 `Permute`) / `Permute` / `Broadcast` / `Layout`;
/// `Reshape` is carried for recognition + keying only (a reshape of a contiguous
/// producer is the identity linear-index map — genuine rank-change emit belongs
/// to items 03/10).
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum View {
    /// Read operand `i` at the iteration coordinate — no layout change (default).
    #[default]
    Identity,
    /// Read a permutation of the producer: iteration axis `d` indexes producer
    /// axis `perm[d]`. `perm` is a permutation of `0..rank` (the rank-2 case is a
    /// transpose); validate with [`View::is_valid`].
    Permute {
        /// Permutation of `0..rank`: iteration axis `d` → producer axis `perm[d]`.
        perm: Vec<u8>,
    },
    /// Broadcast a lower-rank / size-1 producer up to the iteration shape: `bcast`
    /// marks the iteration axes the producer does **not** vary along (stride 0).
    /// The named IR form of what [`unpopped_vocab::OperandKey`]'s
    /// broadcast mask already encodes on the schedule side.
    Broadcast {
        /// Iteration axes along which the producer is broadcast (stride 0).
        #[serde(with = "crate::text::axis")]
        bcast: AxisMask,
    },
    /// The producer is contiguous with a different logical rank but the **same**
    /// linear element order, so reading is a pure linear-index pass-through.
    /// Carries the producer rank for contract/keying only (no address math).
    Reshape {
        /// Logical rank of the pre-reshape producer.
        producer_rank: u8,
    },
    /// An explicit strided read: iteration coordinate `c` reads element
    /// `base_offset + sum_d c[d] * stride[d]`. Unlike the four variants above this
    /// one **carries extents**: `shape` must equal the op's iteration extents (a
    /// caller precondition, checked by the oracle, because the structure key still
    /// abstracts numeric extents away), and `stride` is the truth for this input:
    /// the operand's own runtime strides are not consulted, so the operand must
    /// not carry a broadcast mask. It says what the four variants cannot (a
    /// strided slice, a reshape of a dense producer to another rank, any
    /// `unpopped_vocab::layout_algebra::Layout` of one mode per axis). Counts as
    /// address-affecting like `Permute`. Axis order is the iteration order
    /// (last axis fastest); [`crate::view_layout`] converts to and from a `Layout`.
    Layout {
        /// Extents, one per iteration axis; each `>= 1`.
        shape: Vec<i64>,
        /// Element strides, one per iteration axis; each `>= 0`.
        stride: Vec<i64>,
    },
    /// A [`View::Layout`] whose axes are hierarchical (a nested layout): each iteration axis is a list of `(extent,
    /// stride)` modes, fastest first, and its extent is their product. The coordinate of an axis is split into one digit
    /// per mode (mixed radix, the first mode the fastest), and the element read is the sum of every digit times its mode's
    /// stride. Like `Layout` it carries extents, takes no broadcast mask and counts as address-affecting.
    Nested {
        /// Per iteration axis, in iteration order, its non-empty list of modes; each extent `>= 1`, each stride `>= 0`.
        axes: Vec<Vec<(i64, i64)>>,
    },
}

impl View {
    /// The extent of each iteration axis a view that carries extents declares ([`View::Layout`], [`View::Nested`]);
    /// `None` for the others, and for a `Nested` whose product overflows.
    #[must_use]
    pub fn declared_extents(&self) -> Option<Vec<i64>> {
        match self {
            View::Layout { shape, .. } => Some(shape.clone()),
            View::Nested { axes } => axes
                .iter()
                .map(|modes| modes.iter().try_fold(1i64, |n, &(e, _)| n.checked_mul(e)))
                .collect(),
            View::Identity
            | View::Permute { .. }
            | View::Broadcast { .. }
            | View::Reshape { .. } => None,
        }
    }
}

impl View {
    /// `true` iff structurally well-formed for an op iterating over `rank` axes: a
    /// `Permute` must carry a true permutation of `0..rank`; the other variants are
    /// always well-formed. Extent agreement between the declared view and the
    /// runtime `shape[]`/stride arrays is a *caller* precondition (the same trust
    /// level as the RowReduce `n_out`/`k` contract), because
    /// [`unpopped_vocab::StructureKey`] deliberately abstracts numeric
    /// extents away.
    #[must_use]
    pub fn is_valid(&self, rank: u8) -> bool {
        match self {
            View::Identity | View::Broadcast { .. } | View::Reshape { .. } => true,
            View::Permute { perm } => is_permutation(perm, rank),
            View::Layout { shape, stride } => {
                shape.len() == rank as usize
                    && stride.len() == rank as usize
                    && shape.iter().all(|&s| s >= 1)
                    && stride.iter().all(|&d| d >= 0)
            }
            View::Nested { axes } => {
                axes.len() == rank as usize
                    && axes.iter().all(|modes| {
                        !modes.is_empty() && modes.iter().all(|&(e, s)| e >= 1 && s >= 0)
                    })
                    && self.declared_extents().is_some()
            }
        }
    }

    /// `true` for [`View::Identity`] — the back-compat default that leaves address
    /// math unchanged.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self, View::Identity)
    }
}

/// `true` iff `perm` is a permutation of `0..rank` (each axis in range, no dup).
fn is_permutation(perm: &[u8], rank: u8) -> bool {
    if perm.len() != rank as usize {
        return false;
    }
    let mut seen = 0u64;
    for &a in perm {
        // `a >= 64` guard keeps the shift in range regardless of a bogus `rank`;
        // any valid axis is `< rank <= MAX_RANK (8)`.
        if a as usize >= rank as usize || a >= 64 {
            return false;
        }
        let bit = 1u64 << a;
        if seen & bit != 0 {
            return false; // duplicate axis
        }
        seen |= bit;
    }
    true
}

/// Out-of-bounds policy for an [`ReadIndex::Indexed`] read (increment 4, GATHER).
/// The index tensor's value can name a position outside `[0, extent)` along the
/// gathered axis (a stale index, a negative index, an index past the source
/// extent); this picks the semantics — matched EXACTLY to what the bespoke
/// kernels do (`crates/baracuda-kernels-sys/kernels/include/baracuda_indexing.cuh`
/// / `baracuda_embedding.cuh`), the charter being "express the bespoke
/// functionality".
///
/// **Negative indices are always treated as out-of-bounds** (there is NO
/// PyTorch-style from-end wrap): the bespoke gather / index_select / embedding
/// all bounds-check `idx < 0 || idx >= extent` and skip / zero — confirmed per
/// kernel. A from-end-wrap policy is a deliberate non-feature here (bespoke
/// parity).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OobPolicy {
    /// Leave the output element **unwritten** when the index is out of range —
    /// the bespoke `gather` / `index_select` semantics (`continue;` before the
    /// store; the cell keeps its prior content). A store predicate; NO OOB load
    /// occurs (the emitter clamps the load address in-bounds and guards the
    /// store).
    Skip,
    /// Clamp the index to `[0, extent-1]` (`min(max(idx,0),extent-1)`) and always
    /// store — a generator-only policy (no bespoke op clamps; it exists for the
    /// coverage surface + the on-device probe). Assumes a **non-empty** gathered
    /// axis (`extent >= 1`); a 0-extent source axis has no valid target and is a
    /// degenerate shape.
    Clamp,
    /// Store the op's zero fill (`0`) when the index is out of range — the
    /// bespoke `embedding` semantics (OOB / negative / padding row → a zeroed
    /// output row). A store SELECT; no OOB load (address clamped in-bounds).
    ZeroFill,
}

/// How input operand `i` gets the address for ONE iteration axis — the
/// **data-dependent** read role (increment 4, GATHER; the first access pattern
/// whose address is a runtime tensor value, not a compile-time layout fact).
/// Lives per-input on [`OpDef::read_index`], parallel to [`OpDef::views`] and for
/// the identical reason: it is a per-operand *read-through* the value-math
/// walkers (optimizer/e-graph, `contract`, `pattern`) must not see, so it is NOT
/// a [`ScalarExpr`] node and NOT an [`Access`] variant. `Direct` (the default)
/// reads at the iteration coordinate (today's behavior); `Indexed` replaces the
/// coordinate along one axis with a value loaded from an integer index operand.
///
/// This is orthogonal to [`View`] (a compile-time layout remap): a view reorders
/// which *coordinate* pairs with which stride; an `Indexed` read substitutes a
/// runtime *value* for one coordinate. v1 keeps them mutually exclusive on the
/// same input (a gathered-and-permuted operand is deferred — see the plan gate).
// ReadIndex is intentionally NOT `#[non_exhaustive]`, the `EpilogueKind` rationale:
// 39 sites match it, and an emitter that silently ignored a new read-index kind
// would compute WRONG ADDRESSES rather than fail. A new variant must surface as a
// build break at every one of those sites so each can wire it or explicitly reject.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum ReadIndex {
    /// Read operand `i` at the iteration coordinate — no indexing (default; every
    /// pre-increment-4 op). Byte-identical emission.
    #[default]
    Direct,
    /// Read operand `i` with iteration axis `axis` replaced by the value loaded
    /// from `index_operand` (an integer tensor) at the iteration coordinate:
    /// `operand_i[..., index_operand[coord], ...]` (the substituted term is
    /// `idx·stride[axis]` instead of `c{axis}·stride[axis]`). The index operand is
    /// itself a keyed input read through its own strides — a **full-shape** index
    /// (its key varies on every axis) is a torch-`gather`; a **1-D** index (its
    /// key broadcasts on every axis except `axis`) is an `index_select`/embedding.
    /// One mechanism, distinguished purely by the index operand's broadcast mask.
    ///
    /// `index_dtype` (`I32`/`I64`) rides HERE, on the op — NOT in the structure
    /// key (which carries a single operand-0 dtype and cannot express a
    /// per-operand index dtype). It selects the emitted index-load type and the
    /// `entry_point` symbol infix (`gather_f32_i32` vs `gather_f32_i64`), the same
    /// way increment 0b's non-primary u8 output dtype rides `OpDef::out_dtype` +
    /// the symbol rather than the token. See the plan gate for the full rule set.
    Indexed {
        /// Which input operand supplies the index values (an integer tensor).
        index_operand: u8,
        /// The iteration axis whose coordinate the index value replaces.
        axis: u8,
        /// Out-of-range behavior (bespoke-matched).
        oob: OobPolicy,
        /// Index element dtype — `I32` or `I64` (rides the op, not the key).
        #[serde(with = "crate::text::ek")]
        index_dtype: ElementKind,
    },
}

impl ReadIndex {
    /// `true` for [`ReadIndex::Direct`] — the back-compat default that reads at
    /// the iteration coordinate (byte-identical address math).
    #[must_use]
    pub fn is_direct(&self) -> bool {
        matches!(self, ReadIndex::Direct)
    }
}

/// Runtime base element offset for one operand (BASE_OFFSET SLICE — the post-ramp
/// increment that closes rope's pair-partner cross-read). [`Self::Zero`] (the
/// default) emits nothing and is byte-identical to today's kernels;
/// [`Self::Runtime`] adds a `long long off{i}` launch argument to the operand's
/// base pointer at kernel ENTRY — a per-launch value in **element units**, applied
/// BEFORE all per-element address math (so on a strided pair-split view it is the
/// view ORIGIN, never multiplied by any stride). This is a runtime launch-arg
/// slice: NOT a compile-time [`View`] layout remap (`View::is_valid` has no slot
/// for a runtime value) and NOT a [`ReadIndex`] data-dependent gather (there is no
/// index tensor) — it rides its own parallel [`OpDef::base_offsets`] Vec for the
/// identical reason those do (a per-operand *address-through* the value-math
/// walkers — optimizer/e-graph, `contract`, `pattern` — must not see, so it is
/// NOT a [`ScalarExpr`] node and NOT an [`Access`] variant, forcing zero new
/// exhaustive-match arms). Only the PRESENCE mask (which operands carry a
/// `Runtime` offset) is compile-time; the offset VALUE never enters the IR or the
/// structure key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BaseOffset {
    /// No offset — the operand's base pointer is unchanged (byte-identical
    /// emission; every pre-increment operand).
    #[default]
    Zero,
    /// A runtime `long long off` launch argument added to the operand base at
    /// kernel entry (element units, applied before all address math).
    Runtime,
}

impl BaseOffset {
    /// `true` for [`BaseOffset::Zero`] — the byte-identical default (no launch
    /// arg, no pointer bump, no symbol suffix).
    #[must_use]
    pub fn is_zero(self) -> bool {
        matches!(self, BaseOffset::Zero)
    }
}

/// How a [`WriteIndex::ScatterIndexed`] output combines the scattered value into
/// its (data-dependent) destination cell (increment 5, SCATTER). Duplicate
/// indices name the same output cell from multiple threads, so the combine op's
/// algebra decides the op's **determinism class** — the core discipline of this
/// increment:
///
/// - [`Self::Assign`] — a plain store (last-writer-wins on a duplicate-target
///   race). Deterministic **iff the caller guarantees unique target indices**
///   (the documented `scatter`/`scatter_nd` precondition — bespoke
///   `indexing/scatter.cu` documents the same "last writer wins" race). No
///   accumulation, no atomic.
/// - [`Self::AtomicAdd`] — `atomicAdd`. Its determinism SPLITS on dtype:
///   **integer** add is exact + associative, so the accumulated RESULT is
///   order-independent ⇒ deterministic (bincount / integer scatter_add ship
///   unconditionally); **floating-point** add is non-associative and
///   `atomicAdd`'s completion order varies run-to-run ⇒ genuinely
///   [`crate::backend::VariantFidelity::Nondeterministic`] (ships only as a
///   gated variant; the deterministic default is the gather-sum reformulation).
/// - [`Self::AtomicMax`] / [`Self::AtomicMin`] — `atomicMax`/`atomicMin`. A
///   selection (returns one input verbatim, no rounding), so max/min over a set
///   is associative + commutative + order-independent for BOTH integer and
///   floating cells ⇒ the accumulated result is deterministic. v1 supports the
///   native-atomic INTEGER cells only (float has no native `atomicMax`; a CAS
///   emulation is a follow-up) — the plan gate enforces this.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WriteCombine {
    /// Plain store. Deterministic only with unique target indices.
    Assign,
    /// `atomicAdd`. Deterministic for integer cells; non-deterministic for FP.
    AtomicAdd,
    /// `atomicMax`. Order-independent (selection); integer cells in v1.
    AtomicMax,
    /// `atomicMin`. Order-independent (selection); integer cells in v1.
    AtomicMin,
}

impl WriteCombine {
    /// `true` if this combine accumulates through a **floating-point atomic add**
    /// for `out_dtype` — the one order-nondeterministic case (FP `atomicAdd`).
    /// Integer `AtomicAdd`, `Assign`, and `AtomicMax`/`AtomicMin` all produce an
    /// order-independent result ⇒ `false`. Drives the base-vs-variant split in
    /// `baracuda_cuda_emit::cuda` (an FP-atomic scatter lowers its deterministic gather-sum
    /// as the base and the atomic as the `Nondeterministic` variant).
    #[must_use]
    pub fn is_fp_atomic_add(self, out_dtype: ElementKind) -> bool {
        matches!(self, WriteCombine::AtomicAdd) && !is_integer_kind(out_dtype)
    }
}

/// `true` for an integer [`ElementKind`] (the exact-associative-add dtypes). A
/// local mirror of `plan::is_int_dtype` so [`WriteCombine`] can classify without
/// a plan dependency; the `_` arm keeps a future dtype conservative (treated as
/// non-integer ⇒ the safe nondeterministic-variant route for an atomic add).
#[must_use]
fn is_integer_kind(dt: ElementKind) -> bool {
    matches!(
        dt,
        ElementKind::I32
            | ElementKind::I64
            | ElementKind::I8
            | ElementKind::U8
            | ElementKind::I16
            | ElementKind::U16
            | ElementKind::U32
            | ElementKind::U64
            | ElementKind::I4
            | ElementKind::U4
            | ElementKind::I2
            | ElementKind::U2
            | ElementKind::B1
    )
}

/// How the **single output** gets the address for ONE iteration axis — the
/// **data-dependent WRITE** role (increment 5, SCATTER; the write-side mirror of
/// increment 4's [`ReadIndex`]). Lives on [`OpDef::write_index`] as ONE role (v1
/// scatters into one output), and — exactly like [`ReadIndex`] — is a per-operand
/// *address-through* the value-math walkers (optimizer/e-graph, `contract`,
/// `pattern`) must not see, so it is NOT a [`ScalarExpr`] node and NOT an
/// [`Access`] variant. `Direct` (the default) writes at the iteration coordinate
/// (today's behavior, byte-identical); `ScatterIndexed` replaces the output
/// coordinate along one axis with a value loaded from an integer index operand,
/// and the store becomes the [`WriteCombine`] op.
///
/// The iteration domain of a scatter is the **updates/source** domain (one thread
/// per update element), NOT the destination — the destination extent along the
/// scattered axis differs, so it rides a dedicated launch scalar (`sext`), the
/// write-side mirror of gather's `gext`. Out-of-range indices are **skipped**
/// (bespoke `scatter`/`scatter_add`/`index_add`/`bincount` all `continue;` — no
/// negative-index wrap).
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum WriteIndex {
    /// Write the output at the iteration coordinate — no scatter (default; every
    /// pre-increment-5 op). Byte-identical emission.
    #[default]
    Direct,
    /// Write the output with iteration axis `axis` replaced by the value loaded
    /// from `index_operand` (an integer input tensor) at the iteration
    /// coordinate: `out[..., index_operand[coord], ...] (combine)= value` (the
    /// substituted term is `idx·stride_out[axis]` instead of
    /// `c{axis}·stride_out[axis]`). A **full-shape** index (its key varies on
    /// every axis) is a torch-`scatter`/`scatter_add`; a **1-D** index (its key
    /// broadcasts on every axis except `axis`) is an `index_add`. One mechanism,
    /// distinguished purely by the index operand's broadcast mask — the write-side
    /// mirror of [`ReadIndex::Indexed`].
    ///
    /// `index_dtype` (`I32`/`I64`) rides HERE, on the op — NOT the structure key
    /// (single operand-0 dtype), exactly like [`ReadIndex::Indexed`]; it selects
    /// the emitted index-load type + the `entry_point` symbol infix.
    ScatterIndexed {
        /// Which input operand supplies the index values (an integer tensor). May
        /// equal the value operand (bincount indexes `Input(0)` = the data itself
        /// and writes a `Const(1)`), unlike a gather where an input can't index
        /// itself — a scatter's index selects the DESTINATION, not a source read.
        index_operand: u8,
        /// The iteration axis whose coordinate the index value replaces in the
        /// OUTPUT address.
        axis: u8,
        /// How the value combines into the destination cell (store / atomic).
        combine: WriteCombine,
        /// Out-of-range behavior. v1 supports [`OobPolicy::Skip`] only — every
        /// bespoke scatter/scatter_add/index_add/bincount skips an OOB target.
        oob: OobPolicy,
        /// Index element dtype — `I32` or `I64` (rides the op, not the key).
        #[serde(with = "crate::text::ek")]
        index_dtype: ElementKind,
    },
}

impl WriteIndex {
    /// `true` for [`WriteIndex::Direct`] — the back-compat default that writes at
    /// the iteration coordinate (byte-identical address math).
    #[must_use]
    pub fn is_direct(&self) -> bool {
        matches!(self, WriteIndex::Direct)
    }

    /// The [`WriteIndex::ScatterIndexed`] fields `(index_operand, axis, combine,
    /// oob, index_dtype)`, or `None` for [`WriteIndex::Direct`]. The single
    /// accessor the emitter + its backstop read so they stay in lockstep.
    #[must_use]
    pub fn scatter(&self) -> Option<(u8, u8, WriteCombine, OobPolicy, ElementKind)> {
        match self {
            WriteIndex::ScatterIndexed {
                index_operand,
                axis,
                combine,
                oob,
                index_dtype,
            } => Some((*index_operand, *axis, *combine, *oob, *index_dtype)),
            WriteIndex::Direct => None,
        }
    }
}

/// An op definition — the **algorithm** half of the algorithm/schedule split.
///
/// Names the op, its input-operand count, the output expression, the accepted
/// dtypes, and the access pattern. The generator fans one `OpDef` out across
/// many [`unpopped_vocab::StructureKey`] cells (the schedule half).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpDef {
    /// Stable op name — used in generated symbol names and the FKC contract.
    pub name: String,
    /// Number of input operands the body references.
    pub n_inputs: u8,
    /// Output `= body` evaluated at each coordinate.
    pub body: ScalarExpr,
    /// Dtypes this op accepts.
    #[serde(with = "crate::text::ek_vec")]
    pub dtypes: Vec<ElementKind>,
    /// Iteration pattern.
    pub access: Access,
    /// Per-input layout view (index `i` ↔ `Input(i)`). Empty ⇒ every input is
    /// [`View::Identity`] (back-compat: every existing `OpDef` is view-free). When
    /// non-empty, length **must** equal `n_inputs`. Set via [`OpDef::with_views`].
    pub views: Vec<View>,
    /// Output element dtype when it differs from the key (input) dtype. `None`
    /// (every uniform-dtype constructor) ⇒ output dtype == key dtype — the
    /// behavior every pre-0b op has, unchanged. The legal `Some(_)` set is
    /// validated AOT by `plan::assert_valid_out_dtype`:
    ///
    /// - **`Some(U8)`** — a `u8` 0/1 mask. On an [`Access::Elementwise`] body
    ///   whose ROOT is a `Cmp*` predicate (the `elementwise_pred` case, the FKC
    ///   "comparison → U8 mask" convention), or on an [`Access::Reduction`]
    ///   whose `post` root is a `Cmp*` (a boolean `any`/`all` reduce). The
    ///   store converts the exact 0.0/1.0 to `u8`.
    /// - **`Some(I64)`** — a widened integer output (increment 0e), only on an
    ///   [`Access::Reduction`] with `Sum` + an identity `Reduced(0)` post
    ///   (a `count`/sum-widening reduce). Exact for an integer accumulator;
    ///   exact for a float accumulator only while the count ≤ 2²⁴ — a caller
    ///   precondition (the key abstracts extents away), at the `Coord` trust
    ///   level.
    ///
    /// Keying is untouched: `StructureKey.dtype` stays operand-0 (input) dtype
    /// per the schema ("v1 assumes a uniform operand dtype; mixed-dtype folds
    /// in a follow-up"); the caller's output `OperandDesc` carries the hetero
    /// dtype, which only shapes that operand's own layout facts.
    #[serde(with = "crate::text::ek_opt")]
    pub out_dtype: Option<ElementKind>,
    /// Additional output bodies for a **multi-output** elementwise op (increment
    /// 1). Output 0 is [`OpDef::body`]; each entry here is one further output,
    /// evaluated at the same coordinate over the same inputs. **Empty for every
    /// single-output op** (`n_outputs() == 1`), which is every op built by every
    /// pre-increment-1 constructor — so `body` stays output 0 and every existing
    /// body-walker (`params_used`/`count_flops`/dtype plumbing/`derive_pattern`)
    /// operates on it unchanged, and emission is **byte-identical**. Non-empty
    /// only via [`OpDef::elementwise_multi`]; `Access::Elementwise` only in v1
    /// (validated at `plan::build_plan`, with an emitter backstop in `cuda`).
    ///
    /// The value proposition is **cross-body CSE**: all output bodies are
    /// interned into ONE [`ExprDag`] ([`ExprDag::from_exprs`]) so a subexpression
    /// shared between outputs (the `dy` load, an interior product) becomes one
    /// hoisted `tmp` referenced by multiple stores — strictly fewer global loads
    /// than decomposing into N single-output kernels.
    pub extra_out_bodies: Vec<ScalarExpr>,
    /// Per-EXTRA-output element dtype for a **hetero multi-output** op (the
    /// dropout-class increment). `extra_out_dtypes[j]` is output `(j+1)`'s dtype;
    /// `None` ⇒ that output is uniform (`== key dtype`). Output 0's hetero dtype
    /// stays on [`Self::out_dtype`] (unchanged). **EMPTY for every single-output
    /// op and every UNIFORM multi-output op** — so emission is byte-identical
    /// (`extra_out_dtypes.is_empty()` ⇒ `out_dtype_of(j)` resolves to the key
    /// dtype for every extra output, exactly the pre-increment behaviour). Length,
    /// when non-empty, **MUST equal `extra_out_bodies.len()`**. The legal `Some(_)`
    /// set is exactly the single-output [`Self::out_dtype`] set applied per-output:
    /// `Some(U8)` with a `Cmp*`-root body (the FKC "comparison → U8 mask"
    /// convention). This authored legality is validated at
    /// `plan::assert_valid_multi_output` (G1) and emitter-backstopped in
    /// `cuda::assert_multi_output_lowerable` (G5). Note the store is driven by this
    /// AUTHORED dtype (`out_dtype_of`), so the gate and the emitter read one source
    /// — no key-side cross-check is possible or needed: `OperandKey` carries no
    /// per-operand dtype, so author↔caller output-dtype agreement is an honest
    /// CALLER PRECONDITION (like buffer aliasing / exact extents), documented at
    /// `plan::assert_valid_multi_output`. Set only via
    /// [`OpDef::elementwise_multi_hetero`].
    #[serde(with = "crate::text::ek_opt_vec")]
    pub extra_out_dtypes: Vec<Option<ElementKind>>,
    /// Per-input **data-dependent read role** (index `i` ↔ `Input(i)`; increment
    /// 4, GATHER). Empty ⇒ every input is [`ReadIndex::Direct`] (back-compat:
    /// every pre-increment-4 op is index-free, so address math + the whole
    /// `views`-orthogonal read stays byte-identical). When non-empty, length
    /// **must** equal `n_inputs`. Set via [`OpDef::with_indexed`] (or the
    /// [`OpDef::gather`]/[`OpDef::index_select`]/[`OpDef::embedding`] convenience
    /// constructors). Only a [`ReadIndex::Indexed`] entry changes emission (the
    /// axis-substitution in the strided offset); validated at the TOP of
    /// `plan::build_plan` (`assert_valid_gather`) with an independent emitter
    /// backstop in [`Backend::lower`](crate::backend::Backend::lower).
    pub read_index: Vec<ReadIndex>,
    /// The output's **data-dependent write role** (increment 5, SCATTER) — the
    /// write-side mirror of [`Self::read_index`]. [`WriteIndex::Direct`] (the
    /// default for every pre-increment-5 constructor) ⇒ the output is written at
    /// the iteration coordinate, byte-identical. A [`WriteIndex::ScatterIndexed`]
    /// role substitutes a runtime index value for one OUTPUT-axis coordinate and
    /// turns the store into a [`WriteCombine`] op; set via [`OpDef::with_scatter`]
    /// (or the [`OpDef::scatter`]/[`OpDef::scatter_add`]/[`OpDef::index_add`]/
    /// [`OpDef::bincount`] convenience constructors). Validated at the TOP of
    /// `plan::build_plan` (`assert_valid_scatter`) with an independent emitter
    /// backstop in [`Backend::lower`](crate::backend::Backend::lower).
    pub write_index: WriteIndex,
    /// Per-input **runtime base element offset** (BASE_OFFSET SLICE) — index `i` ↔
    /// `Input(i)`, the parallel-Vec mirror of [`Self::views`]/[`Self::read_index`].
    /// **Empty ⇒ every input is [`BaseOffset::Zero`]** (byte-identical back-compat:
    /// every pre-increment op is offset-free, so address math stays byte-identical).
    /// When non-empty, length **must** equal `n_inputs` (same rule as `views`/
    /// `read_index`). A [`BaseOffset::Runtime`] entry adds a `long long off{i}`
    /// launch arg bumped onto the operand's base pointer at kernel entry (element
    /// units, applied before all per-element address math). Set via
    /// [`OpDef::with_base_offsets`]. A non-empty all-`Zero` vec is semantically
    /// identical to empty — presence is `any(Runtime)` (`plan::op_has_offset`).
    /// Validated at the TOP of `plan::build_plan` (`assert_valid_offsets`) with an
    /// independent emitter backstop in the backend.
    pub base_offsets: Vec<BaseOffset>,
    /// The **single output's** runtime base element offset — the output-side mirror
    /// of [`Self::write_index`] (default [`BaseOffset::Zero`], byte-identical). A
    /// [`BaseOffset::Runtime`] output adds a `long long offo` launch arg bumped onto
    /// the output base pointer at kernel entry (element units).
    pub out_base_offset: BaseOffset,
    /// The **output view** (a `write_slice`): where each iteration coordinate is stored. [`View::Identity`] (every constructor) is
    /// the dense output at the output operand's own strides. A [`View::Layout`] stores coordinate `c` at element
    /// `sum_d c[d] * stride[d]`; its `shape` is the iteration extents and its `stride` is the truth for the output (the output
    /// operand's strides are not consulted). Set via [`OpDef::with_output_view`]. The plan gate admits it only for a backend that
    /// declares [`Backend::output_views`](crate::backend::Backend::output_views), on a single-output [`Access::Elementwise`] op
    /// without a scatter, with a layout that writes no element twice.
    #[serde(default)]
    pub out_view: View,
}

impl OpDef {
    /// Build an elementwise op from a name, input count, accepted dtypes, and a
    /// body expression.
    #[must_use]
    pub fn elementwise(name: &str, n_inputs: u8, dtypes: &[ElementKind], body: Expr) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: body.0,
            dtypes: dtypes.to_vec(),
            access: Access::Elementwise,
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build an elementwise **predicate** op: `body`'s root must be a `Cmp*`
    /// comparison, and the output is stored as a **u8 `1`/`0` mask**
    /// (`out_dtype = Some(U8)`) — the FKC §4.1 "comparison → U8 mask" shape.
    /// `dtypes` are the accepted *input* dtypes (the key dtype); the store's
    /// float→u8 conversion is exact because a `Cmp*` root yields exactly 0.0 or
    /// 1.0. The root-is-cmp rule (and the Elementwise-only rule) is enforced at
    /// plan time by `assert_valid_out_dtype` — a non-predicate body with a u8
    /// output would truncate silently and is an authoring error, not a miss.
    #[must_use]
    pub fn elementwise_pred(name: &str, n_inputs: u8, dtypes: &[ElementKind], body: Expr) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: body.0,
            dtypes: dtypes.to_vec(),
            access: Access::Elementwise,
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: Some(ElementKind::U8),
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **multi-output** elementwise op (increment 1): one kernel that
    /// writes `bodies.len()` outputs from a shared body-DAG. `bodies[0]` is
    /// output 0 ([`OpDef::body`]); `bodies[1..]` become [`OpDef::extra_out_bodies`].
    /// Every body is evaluated at the same coordinate over the same `n_inputs`
    /// inputs, and all outputs share the iteration shape (elementwise-map).
    ///
    /// This clears the elementwise BACKWARD surface: `mul_backward` computes
    /// `da = dy·b` AND `db = dy·a` in one pass, and the shared subexpressions (the
    /// `dy` load, an interior product) CSE into one hoisted `tmp` referenced by
    /// both stores (via [`ExprDag::from_exprs`]) — the whole value proposition
    /// over decomposing into N single-output kernels.
    ///
    /// v1 scope (validated at `plan::build_plan`, emitter-backstopped in `cuda`):
    /// `Access::Elementwise` only; **uniform dtype across all outputs**
    /// (`out_dtype`/`extra_out_dtypes` all `None` — for a per-output hetero dtype,
    /// e.g. a U8 keep-mask beside an F32 value, use
    /// [`OpDef::elementwise_multi_hetero`]); each body may read
    /// `Input`/`Const`/`Param` but NOT `Reduced`/`Coord` (those are other access
    /// spaces); outputs must not be broadcast/flipped and must not alias inputs
    /// (in-place is deferred). `1 ≤ n_outputs` and `n_inputs + n_outputs ≤
    /// MAX_OPERANDS`.
    ///
    /// # Panics
    /// If `bodies` is empty (a multi-output op needs at least one output).
    #[must_use]
    pub fn elementwise_multi(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        bodies: Vec<Expr>,
    ) -> Self {
        // Delegate to the hetero constructor with an all-`None` (uniform) dtype
        // per output — byte-identical to the pre-hetero behaviour (`out_dtype` and
        // `extra_out_dtypes` both stay empty/`None`, so `out_dtype_of(j)` resolves
        // to the key dtype for every output and every store is unchanged).
        Self::elementwise_multi_hetero(
            name,
            n_inputs,
            dtypes,
            bodies.into_iter().map(|b| (b, None)).collect(),
        )
    }

    /// Build a **hetero multi-output** elementwise op (the dropout-class
    /// increment): one kernel that writes `bodies.len()` outputs, each through its
    /// **own** element dtype, from a shared body-DAG. `bodies[j]` is `(body_j,
    /// dtype_j)`: `bodies[0]`'s body is output 0 ([`OpDef::body`]) and its dtype
    /// (when `Some`) is [`OpDef::out_dtype`]; `bodies[1..]`'s bodies become
    /// [`OpDef::extra_out_bodies`] and their dtypes [`OpDef::extra_out_dtypes`]. A
    /// `None` dtype means that output is uniform (`== key dtype`) — passing all
    /// `None` reproduces [`OpDef::elementwise_multi`] exactly (`out_dtype` `None`,
    /// `extra_out_dtypes` empty), which is the byte-identical uniform path.
    ///
    /// The v1 vehicle is `dropout_fw`: output 0 = the F32 value
    /// `Input(0) * Select(Input(1) < keep_prob, scale, 0.0)` (uniform), output 1 =
    /// the U8 keep-mask `Input(1) < keep_prob` (a shared `Cmp*` node, hoisted once
    /// by cross-body CSE). The per-output store conversion (`Cmp*` `0.0/1.0` → U8,
    /// exact) is applied at the STORE SITE, never baked into the shared DAG node,
    /// so output 0 still consumes the compute-dtype comparison inside its `Select`.
    ///
    /// v1 hetero scope (authored legality validated at
    /// `plan::assert_valid_multi_output`, G1, emitter-backstopped in
    /// `cuda::assert_multi_output_lowerable`, G5 — no key-side cross-check, since
    /// `OperandKey` carries no per-operand dtype; see the caller-precondition note
    /// there): the only legal per-output hetero dtype is `Some(U8)`, and only when
    /// that output's body ROOT is a `Cmp*` predicate (so the U8 store is the exact
    /// `0.0/1.0` mask). Every other per-output legality/shape rule is inherited from
    /// [`OpDef::elementwise_multi`] (`Access::Elementwise`, no `Reduced`/`Coord`,
    /// non-broadcast/-flipped outputs, `n_inputs + n_outputs ≤ MAX_OPERANDS`).
    ///
    /// `extra_out_dtypes` is stored **empty when every extra output is uniform**
    /// (all `bodies[1..]` dtypes are `None`) so the uniform emission stays
    /// byte-identical; it is materialized (length `== extra_out_bodies.len()`) only
    /// when at least one extra output is hetero.
    ///
    /// # Panics
    /// If `bodies` is empty (a multi-output op needs at least one output).
    #[must_use]
    pub fn elementwise_multi_hetero(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        bodies: Vec<(Expr, Option<ElementKind>)>,
    ) -> Self {
        assert!(
            !bodies.is_empty(),
            "OpDef::elementwise_multi_hetero: needs at least one output body"
        );
        let mut it = bodies.into_iter();
        let (body0, out_dtype) = it.next().expect("non-empty checked above");
        let mut extra_out_bodies: Vec<ScalarExpr> = Vec::new();
        let mut extra_out_dtypes: Vec<Option<ElementKind>> = Vec::new();
        for (b, d) in it {
            extra_out_bodies.push(b.0);
            extra_out_dtypes.push(d);
        }
        // Keep `extra_out_dtypes` EMPTY when every extra output is uniform — the
        // byte-identical uniform-multi path (`out_dtype_of` reads the key dtype).
        if extra_out_dtypes.iter().all(Option::is_none) {
            extra_out_dtypes.clear();
        }
        Self {
            name: name.to_string(),
            n_inputs,
            body: body0.0,
            dtypes: dtypes.to_vec(),
            access: Access::Elementwise,
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype,
            extra_out_bodies,
            extra_out_dtypes,
        }
    }

    /// Number of outputs this op writes: `1 + extra_out_bodies.len()`. `1` for
    /// every single-output op (every pre-increment-1 constructor).
    #[must_use]
    pub fn n_outputs(&self) -> u8 {
        // `+ 1` for `body` (output 0). A catalog author who overflows `u8` with
        // output bodies has bigger problems; `MAX_OPERANDS` (8) gates it long first.
        1 + u8::try_from(self.extra_out_bodies.len()).expect("extra_out_bodies exceeds u8")
    }

    /// All output bodies in order: `body` (output 0) then `extra_out_bodies`. The
    /// canonical iterator for the multi-output emitters (interned together into
    /// one [`ExprDag`]) and the plan/backstop walks (gate every output body).
    #[must_use]
    pub fn output_bodies(&self) -> Vec<&ScalarExpr> {
        std::iter::once(&self.body)
            .chain(self.extra_out_bodies.iter())
            .collect()
    }

    /// Build a **last-axis reduction** op: `body` is the per-element pre-reduction
    /// expression (e.g. `input(0).unary(Sqr)` for a mean-of-squares), folded over
    /// the contiguous trailing axis by `op`. The output holds one element per
    /// outer coordinate. This is the legacy default — `axes = EMPTY`, no keepdim —
    /// and is byte-identical to before item 03. See [`Access::Reduction`].
    #[must_use]
    pub fn reduction(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        body: Expr,
        op: ReduceOp,
    ) -> Self {
        Self::reduction_axes(name, n_inputs, dtypes, body, op, AxisMask::EMPTY, false)
    }

    /// Build a reduction over an explicit `axes` set (bit `i` ⇒ axis `i`), with
    /// `keepdim` selecting broadcast-back (size-1 reduced axes) vs. collapse.
    /// `axes == AxisMask::EMPTY` is the last-axis legacy default and reproduces
    /// [`OpDef::reduction`] exactly. The emitter's generalized outer/middle/multi
    /// axis + keepdim handling lands in item 03 step 3; until then a non-empty
    /// mask is *representable* here but only lowered by that follow-up. The
    /// post-expression is the identity `Reduced(0)` (see [`OpDef::reduction_post`]
    /// for the fused-epilogue form), so emission is byte-identical to pre-0e.
    #[must_use]
    pub fn reduction_axes(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        body: Expr,
        op: ReduceOp,
        axes: AxisMask,
        keepdim: bool,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: body.0,
            dtypes: dtypes.to_vec(),
            access: Access::Reduction {
                op,
                axes,
                keepdim,
                post: ScalarExpr::Reduced(0),
                accum: ReductionAccum::Auto,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **last-axis reduction with a fused post-expression** (increment
    /// 0e). `body` is the per-element pre-reduction expression (as
    /// [`OpDef::reduction`]); `op` is the combine; `post` is the epilogue applied
    /// to the finalized fold result, which it references as
    /// [`reduced`]`(0)` — e.g. `norm2 = Sqrt(Sum(Sqr(x)))` is
    /// `reduction_post("norm2", 1, dt, input(0).unary(Sqr), Sum, reduced(0).sqrt())`.
    /// `post` MAY read `Const`/`Param` but NOT `Input` (validated at
    /// `plan::assert_valid_reduction_post`). The post sees the POST-Mean value.
    /// This is the last-axis (`AxisMask::EMPTY`, no keepdim) form; a fused post
    /// over an explicit axis set is a follow-up (construct the `Access` directly).
    #[must_use]
    pub fn reduction_post(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        body: Expr,
        op: ReduceOp,
        post: Expr,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: body.0,
            dtypes: dtypes.to_vec(),
            access: Access::Reduction {
                op,
                axes: AxisMask::EMPTY,
                keepdim: false,
                post: post.0,
                accum: ReductionAccum::Auto,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **fused row-reduction** op (reduce → broadcast → elementwise over
    /// the last axis). `stages` are the ordered reductions (stage `i` →
    /// `Reduced(i)`); `epilogue` is the per-element output (references `Input`s and
    /// `Reduced(0..stages.len())`). `body` is set to the epilogue so the existing
    /// body-walkers (`params_used`/`count_flops`/dtype plumbing) operate on the
    /// row-output expression unchanged. See [`Access::RowReduce`] for the v1 scope.
    #[must_use]
    pub fn row_reduce(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        stages: Vec<ReduceStage>,
        epilogue: Expr,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: epilogue.0.clone(),
            dtypes: dtypes.to_vec(),
            access: Access::RowReduce {
                stages,
                epilogue: epilogue.0,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **contraction** op (`out[m,n] = epilogue(Σ_k lhs[m,k]·rhs[k,n])`).
    /// `epilogue` references the K-sum as `Reduced(0)` (identity: `reduced(0)`);
    /// `body == epilogue`, mirroring [`OpDef::row_reduce`], so every body-walker
    /// (params/flops/ulp/DAG) operates unchanged. v1: exactly 2 inputs, epilogue
    /// over `Reduced(0)` only (fused bias inputs are a follow-up).
    #[must_use]
    pub fn contraction(
        name: &str,
        dtypes: &[ElementKind],
        axes: ContractionAxes,
        epilogue: Expr,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 2,
            body: epilogue.0.clone(),
            dtypes: dtypes.to_vec(),
            access: Access::Contraction {
                axes,
                accum: AccumSpec::WideFloat,
                epilogue: epilogue.0,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// The same contraction under the accumulation policy `accum` (a no-op for any other access). A precision policy
    /// only: the operator stays a sum over `K` (`docs/accum-policies.md`).
    #[must_use]
    pub fn with_accum(mut self, accum: AccumSpec) -> Self {
        if let Access::Contraction { accum: a, .. } = &mut self.access {
            *a = accum;
        }
        self
    }

    /// Build a **fused contraction + bias/activation** op — like
    /// [`OpDef::contraction`] but the `epilogue` may also read `Input(2)`, a
    /// per-column bias `[N]` broadcast over the M rows (the `nn.Linear` bias), so
    /// `out[m,n] = epilogue(Σ_k lhs[m,k]·rhs[k,n], bias[n])` is one launch instead
    /// of a GEMM followed by a separate bias/activation pass. `n_inputs = 3`
    /// (lhs, rhs, bias); `body == epilogue` like [`OpDef::contraction`].
    ///
    /// Fixed to the rank-2 [`ContractionAxes::matmul`] cell: v1 does not combine a
    /// fused bias with the batched form (that combination declines at
    /// `derive_contraction`, which would then trip `build_plan`'s facts assert),
    /// so hardwiring the axes makes the unsupported combo unconstructible.
    #[must_use]
    pub fn contraction_bias(name: &str, dtypes: &[ElementKind], epilogue: Expr) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 3,
            body: epilogue.0.clone(),
            dtypes: dtypes.to_vec(),
            access: Access::Contraction {
                axes: ContractionAxes::matmul(),
                accum: AccumSpec::WideFloat,
                epilogue: epilogue.0,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **prefix scan** op (increment 6): a cumsum/cumprod/cummax/cummin
    /// along `axis` with monoid `op`. `pre` is the per-element pre-map applied
    /// before the fold (identity: `input(0)`); `post` is the per-element epilogue
    /// over the running prefix, which it references as `reduced(0)` (identity:
    /// `reduced(0)`). `body == post`, mirroring [`OpDef::row_reduce`]/
    /// [`OpDef::contraction`], so every body-walker (params/flops/ulp/DAG/
    /// `derive_pattern`) operates on the primary output expr unchanged. v1 admits
    /// `Mean` at a float dtype only and asserts `axis == rank - 1` at `plan::validate_scan`.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per declared parameter of the op; a builder would be a second spelling of the same fields"
    )]
    pub fn scan(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        op: ReduceOp,
        axis: u8,
        reverse: bool,
        exclusive: bool,
        pre: Expr,
        post: Expr,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: post.0.clone(),
            dtypes: dtypes.to_vec(),
            access: Access::Scan {
                op,
                axis,
                reverse,
                exclusive,
                pre: pre.0,
                post: post.0,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// The common no-pre/no-post [`OpDef::scan`]: `pre = input(0)`, `post =
    /// reduced(0)` (both identities — the plain cumulative op).
    #[must_use]
    pub fn scan_simple(
        name: &str,
        dtypes: &[ElementKind],
        op: ReduceOp,
        axis: u8,
        reverse: bool,
        exclusive: bool,
    ) -> Self {
        Self::scan(
            name,
            1,
            dtypes,
            op,
            axis,
            reverse,
            exclusive,
            Expr(ScalarExpr::Input(0)),
            Expr(ScalarExpr::Reduced(0)),
        )
    }

    /// Build a **sliding-window reduction** op (increment 7): a max_pool / avg_pool
    /// / sum_pool / min_pool along `axis` with `size`/`stride`/`dilation`/`pad_lo`/
    /// `pad_hi` and a `count_include_pad` divisor policy (Mean only). `pre` is the
    /// per-tap pre-map applied before the fold (identity: `input(0)`); `post` is the
    /// per-output epilogue over the finalized window result, referenced as
    /// `reduced(0)` (identity: `reduced(0)`). `body == post`, mirroring
    /// [`OpDef::scan`]/[`OpDef::row_reduce`], so every body-walker (params/flops/ulp/
    /// DAG/`derive_pattern`) operates on the primary output expr unchanged. v1
    /// asserts `axis == rank - 1` and the window-param legality at
    /// `plan::validate_window`. See [`Access::Window`].
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per declared parameter of the op; a builder would be a second spelling of the same fields"
    )]
    pub fn window(
        name: &str,
        n_inputs: u8,
        dtypes: &[ElementKind],
        op: ReduceOp,
        axis: u8,
        size: u8,
        stride: u8,
        dilation: u8,
        pad_lo: u8,
        pad_hi: u8,
        count_include_pad: bool,
        pre: Expr,
        post: Expr,
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs,
            body: post.0.clone(),
            dtypes: dtypes.to_vec(),
            access: Access::Window {
                op,
                axis,
                size,
                stride,
                dilation,
                pad_lo,
                pad_hi,
                count_include_pad,
                pre: pre.0,
                post: post.0,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// The common no-pre/no-post single-input [`OpDef::window`]: `pre = input(0)`,
    /// `post = reduced(0)` (the plain pool). `count_include_pad` picks the avg_pool
    /// divisor policy (ignored for Max/Min/Sum).
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per declared parameter of the op; a builder would be a second spelling of the same fields"
    )]
    pub fn window_simple(
        name: &str,
        dtypes: &[ElementKind],
        op: ReduceOp,
        axis: u8,
        size: u8,
        stride: u8,
        dilation: u8,
        pad_lo: u8,
        pad_hi: u8,
        count_include_pad: bool,
    ) -> Self {
        Self::window(
            name,
            1,
            dtypes,
            op,
            axis,
            size,
            stride,
            dilation,
            pad_lo,
            pad_hi,
            count_include_pad,
            Expr(ScalarExpr::Input(0)),
            Expr(ScalarExpr::Reduced(0)),
        )
    }

    /// Build a **row sort** op (increment 8): a values-output sort along the
    /// innermost axis with direction `order`. The output row is a raw-bit
    /// permutation of the input row (dtype-preserving; NaN payloads and `-0.0`
    /// signs preserved). v1 always emits the STABLE pair-sort (`stable: true`
    /// hardwired), so ties keep input order and NaN orders greatest (PyTorch:
    /// asc ⇒ NaN last, desc ⇒ NaN first). `body == Input(0)`, mirroring
    /// [`OpDef::scan`]/[`OpDef::window`], so every body-walker (params/flops/ulp/
    /// DAG/`derive_pattern`) operates on a well-formed expr unchanged. Validated
    /// at `plan::validate_row_sort`. See [`Access::RowSort`].
    #[must_use]
    pub fn row_sort(name: &str, dtype: ElementKind, order: SortOrder) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::RowSort {
                order,
                stable: true,
                out: SortOut::Values,
                limit: SortLimit::Full,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **row argsort** op (increment 8): a single `I32` index output — the
    /// sort permutation of the input row along the innermost axis. Rides the
    /// single-output hetero `out_dtype` precedent (`out_dtype = Some(I32)`, the
    /// bincount/0b shape); the bespoke layer also pegs indices to `i32`. Otherwise
    /// identical to [`OpDef::row_sort`] (same total order ⇒ mutually consistent
    /// with the values-sort of the same `order`). v1 always emits the STABLE
    /// pair-sort. Validated at `plan::validate_row_sort`. See [`Access::RowSort`].
    ///
    /// **Caller precondition:** `k <= 2^31 - 1` — the `I32` index output cannot
    /// represent a position past it (a runtime launch fact; the structure key
    /// carries no extents). The VALUES-sort has no such cap: its `long long` tie
    /// index (review-hardened) is exact at every addressable `k`.
    #[must_use]
    pub fn row_argsort(name: &str, dtype: ElementKind, order: SortOrder) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::RowSort {
                order,
                stable: true,
                out: SortOut::Indices,
                limit: SortLimit::Full,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: Some(ElementKind::I32),
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **fused row sort + argsort** op (increment 9 FUSED_ARGSORT): ONE
    /// kernel writes BOTH the values permutation (to `out_val`, dtype-preserving
    /// raw bits) AND the `I32` index permutation (to `out_idx`) in a single launch
    /// — bespoke's native one-kernel shape (`sort_block_kernel` writes `y_vals`
    /// AND `y_idx` together), eliminating the double-sort of launching
    /// [`OpDef::row_sort`] and [`OpDef::row_argsort`] separately. The two projections
    /// share the identical total order, so they are mutually consistent by
    /// construction (`memcmp`-exact vs the two single-output kernels).
    ///
    /// `out_dtype = None` (output 0 = values, dtype-preserving; the I32 index
    /// output is emitter-hardwired off the entry-point symbol, NOT a per-operand
    /// dtype channel — the same `(int)i` / `int* out` precedent as `row_argsort`).
    /// The structure key must carry THREE operands `[in0, out_val, out_idx]`.
    ///
    /// **Caller precondition:** `k <= 2^31 - 1` — like [`OpDef::row_argsort`] (not
    /// like the values-only [`OpDef::row_sort`], which has no cap): the `I32`
    /// `out_idx` cannot represent a position past it. A runtime launch fact (the
    /// structure key carries no extents). Validated at `plan::validate_row_sort`.
    /// See [`Access::RowSort`] and [`SortOut::Both`].
    #[must_use]
    pub fn row_sort_indices(name: &str, dtype: ElementKind, order: SortOrder) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::RowSort {
                order,
                stable: true,
                out: SortOut::Both,
                limit: SortLimit::Full,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **2-D im2col / unfold** op (increment 11): the pure expanding
    /// structured gather that lowers `Conv2d`. A single rank-4 NCHW input
    /// `[N,C,H_in,W_in]` unfolds into the column matrix `[N, C*kh*kw, oH*oW]`
    /// (Layout A — channel-major then tap, spatial row-major), the exact bespoke
    /// `im2col_2d` + PyTorch `F.unfold` order. `body == Input(0)` (a RAW-BIT copy),
    /// mirroring [`OpDef::window_simple`]/[`OpDef::row_sort`], so every body-walker
    /// (params/flops/ulp/DAG/`derive_pattern`) operates on a well-formed expr
    /// unchanged. The conv geometry `(kernel, stride, pad, dilation)` rides the
    /// [`Access::Im2Col`] node as compile-time literals; the six runtime extents
    /// `(N,C,H_in,W_in,oH,oW)` ride `long long` launch args. `out_dtype = None` (a
    /// pure gather preserves dtype). Validated at `plan::validate_im2col`. See
    /// [`Access::Im2Col`].
    #[must_use]
    pub fn im2col_2d(
        name: &str,
        dtype: ElementKind,
        kernel: (u8, u8),
        stride: (u8, u8),
        pad: (u8, u8),
        dilation: (u8, u8),
    ) -> Self {
        Self::im2col_2d_padded(name, dtype, kernel, stride, pad, pad, dilation)
    }

    /// [`OpDef::im2col_2d`] with the zero-padding of the low and high side of each
    /// spatial axis given separately (KISS `padding_lo` and `padding_hi`). The output
    /// extents are `oH = (H_in + pad_lo.0 + pad_hi.0 - dilation.0*(kh-1) - 1)/stride.0 + 1`,
    /// and `oW` likewise.
    #[must_use]
    pub fn im2col_2d_padded(
        name: &str,
        dtype: ElementKind,
        kernel: (u8, u8),
        stride: (u8, u8),
        pad_lo: (u8, u8),
        pad_hi: (u8, u8),
        dilation: (u8, u8),
    ) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::Im2Col {
                kernel,
                stride,
                pad_lo,
                pad_hi,
                dilation,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **row top-k** op (increment 10 TOPK/BOTTOMK): the fused two-output
    /// `(values, indices)` of [`OpDef::row_sort_indices`] with its writeback CAPPED
    /// to a runtime top-`k_out` — the `k_out` largest elements of each innermost
    /// row, descending-sorted (torch.topk `largest=True`, `sorted=True`), NaN-first
    /// (kernelgen's NaN-greatest convention). Output extent `[batch, k_out]`;
    /// `k_out` is the OUT operand's inner extent, resolved at plan/launch as a
    /// `long long` launch arg (NOT a ctor arg — exactly like `k` for `row_sort`).
    ///
    /// TopK is the strict generalization of `row_sort_indices` — the current code
    /// is exactly its `k_out == k_in` special case (`Full`). It reuses verbatim the
    /// same `pair_lt` total order, both validated RowSort emitter paths (rank base +
    /// bitonic), the raw-bit value writeback, and the `I32` index. The single row
    /// length splits into `k_in`/`k_out`; the store is guarded `if (r < k_out)`.
    ///
    /// **Caller / on-device precondition:** `k_out <= k_in` — a `k_out > k_in`
    /// would leave slots `[k_in, k_out)` unwritten (ranks only reach `k_in - 1`).
    /// The structure key carries no numeric extents, so this is a runtime launch
    /// fact (on-device-validated by `initcheck`), NOT a plan assert — the same trust
    /// tier as the bitonic `k <= 1024`. Inherits argsort's `k_in <= 2^31-1` cap (the
    /// `I32` index output). Validated at `plan::validate_row_sort`. See
    /// [`Access::RowSort`], [`SortOut::Both`], and [`SortLimit::TopK`].
    #[must_use]
    pub fn row_topk(name: &str, dtype: ElementKind) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::RowSort {
                order: SortOrder::Desc,
                stable: true,
                out: SortOut::Both,
                limit: SortLimit::TopK,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Build a **row bottom-k** op (increment 10 TOPK/BOTTOMK): [`OpDef::row_topk`]
    /// with ascending direction — the `k_out` SMALLEST elements of each innermost
    /// row, ascending-sorted (torch.topk `largest=False`, `sorted=True`), NaN-last
    /// (kernelgen's NaN-greatest convention: NaN is excluded until the row holds
    /// fewer than `k_out` non-NaN values). Only `order` differs from `row_topk`
    /// (`Asc` vs `Desc`) — the cap, the fused two-output shape, and every
    /// precondition (`k_out <= k_in`, `k_in <= 2^31-1`) are identical. See
    /// [`OpDef::row_topk`] and [`SortLimit::TopK`].
    #[must_use]
    pub fn row_bottomk(name: &str, dtype: ElementKind) -> Self {
        Self {
            name: name.to_string(),
            n_inputs: 1,
            body: ScalarExpr::Input(0),
            dtypes: vec![dtype],
            access: Access::RowSort {
                order: SortOrder::Asc,
                stable: true,
                out: SortOut::Both,
                limit: SortLimit::TopK,
            },
            views: Vec::new(),
            read_index: Vec::new(),
            write_index: WriteIndex::Direct,
            base_offsets: Vec::new(),
            out_base_offset: BaseOffset::Zero,
            out_view: View::Identity,
            out_dtype: None,
            extra_out_bodies: Vec::new(),
            extra_out_dtypes: Vec::new(),
        }
    }

    /// Attach per-input layout [`View`]s (item 01). `views[i]` applies to
    /// `Input(i)`; `views.len()` must equal `n_inputs`. A view-free op (the common
    /// case) never calls this and keeps `views` empty. The debug assert catches a
    /// generator bug at catalog-build time; per-`Permute` validity is checked later
    /// (in `plan`/`cuda`) once the iteration rank is known.
    #[must_use]
    pub fn with_views(mut self, views: Vec<View>) -> Self {
        debug_assert_eq!(
            views.len(),
            self.n_inputs as usize,
            "OpDef::with_views: views.len() must equal n_inputs"
        );
        self.views = views;
        self
    }

    /// Attach per-input **data-dependent read roles** ([`ReadIndex`], increment
    /// 4). `read_index[i]` applies to `Input(i)`; `read_index.len()` must equal
    /// `n_inputs`. An index-free op (the common case) never calls this and keeps
    /// `read_index` empty. The debug assert catches a generator bug at
    /// catalog-build time; the full v1 rule set (index dtype integer, axis in
    /// range, one gathered input, gather ⊥ view, …) is enforced at plan time by
    /// `assert_valid_gather` once the iteration rank + operand keys are known.
    #[must_use]
    pub fn with_indexed(mut self, read_index: Vec<ReadIndex>) -> Self {
        debug_assert_eq!(
            read_index.len(),
            self.n_inputs as usize,
            "OpDef::with_indexed: read_index.len() must equal n_inputs"
        );
        self.read_index = read_index;
        self
    }

    /// Attach per-input **runtime base element offsets** ([`BaseOffset`], the
    /// BASE_OFFSET SLICE increment). `base_offsets[i]` applies to `Input(i)`;
    /// `base_offsets.len()` must equal `n_inputs`. `out_base_offset` is the single
    /// output's offset. An offset-free op (the common case) never calls this and
    /// keeps `base_offsets` empty + `out_base_offset == Zero` (byte-identical). The
    /// debug assert catches a generator bug at catalog-build time; the full v1 rule
    /// set (Elementwise-only, single-output, force-Strided) is enforced at plan
    /// time by `assert_valid_offsets` and backstopped in `cuda`.
    #[must_use]
    pub fn with_base_offsets(
        mut self,
        base_offsets: Vec<BaseOffset>,
        out_base_offset: BaseOffset,
    ) -> Self {
        debug_assert_eq!(
            base_offsets.len(),
            self.n_inputs as usize,
            "OpDef::with_base_offsets: base_offsets.len() must equal n_inputs"
        );
        self.base_offsets = base_offsets;
        self.out_base_offset = out_base_offset;
        self
    }

    /// Build a **gather** op — `out[coord] = data[coord with `axis` replaced by
    /// index[coord]]` (torch `gather` along `axis`). Two inputs: `Input(0)` is the
    /// gathered `data`, `Input(1)` is the integer `index` tensor (dtype
    /// `index_dtype`, `I32`/`I64`); the body is the identity copy `Input(0)`, read
    /// through the [`ReadIndex::Indexed`] role. The output shape equals the index
    /// shape (a **full-shape** index — the caller keys `Input(1)` dense on every
    /// axis). `oob` picks the out-of-range semantics; the bespoke gather is
    /// [`OobPolicy::Skip`] (silently skips OOB / negative indices), so pass `Skip`
    /// to match it exactly.
    #[must_use]
    pub fn gather(
        name: &str,
        dtypes: &[ElementKind],
        axis: u8,
        oob: OobPolicy,
        index_dtype: ElementKind,
    ) -> Self {
        Self::elementwise(name, 2, dtypes, Expr(ScalarExpr::Input(0))).with_indexed(vec![
            ReadIndex::Indexed {
                index_operand: 1,
                axis,
                oob,
                index_dtype,
            },
            ReadIndex::Direct,
        ])
    }

    /// Build an **index_select** op — `out[..., j, ...] = data[..., idx[j], ...]`
    /// along `axis`, where `idx` is a **1-D** index of length
    /// `out.shape[axis]`. Structurally identical to [`OpDef::gather`] (same
    /// `Input(0)` copy through an `Indexed` role); the ONLY difference is that the
    /// caller keys `Input(1)` as a 1-D index that **broadcasts on every axis
    /// except `axis`** — so the emitted index offset degenerates to
    /// `c{axis}·stride`, exactly the bespoke `index_select` 1-D lookup. Bespoke is
    /// [`OobPolicy::Skip`].
    #[must_use]
    pub fn index_select(
        name: &str,
        dtypes: &[ElementKind],
        axis: u8,
        oob: OobPolicy,
        index_dtype: ElementKind,
    ) -> Self {
        Self::gather(name, dtypes, axis, oob, index_dtype)
    }

    /// Build an **embedding** op — `out[n, :] = weight[ids[n], :]` (a row gather
    /// on `axis 0` of the `[V, D]` weight, `ids` broadcast over the feature axis).
    /// Bespoke embedding zeros the output row on an OOB / negative index, so the
    /// OOB policy is [`OobPolicy::ZeroFill`]. (The bespoke `padding_idx` — zero
    /// the row where `ids[n] == padding_idx` — is a per-op runtime scalar
    /// predicate NOT modeled here in v1; pass a disabled padding_idx, i.e. the
    /// `INT32_MIN` sentinel, to the bespoke oracle so only the OOB path is
    /// exercised. See the deliverable note.)
    #[must_use]
    pub fn embedding(name: &str, dtypes: &[ElementKind], index_dtype: ElementKind) -> Self {
        Self::gather(name, dtypes, 0, OobPolicy::ZeroFill, index_dtype)
    }

    /// Store the output through a layout view (a `write_slice`; see [`OpDef::out_view`]).
    #[must_use]
    pub fn with_output_view(mut self, view: View) -> Self {
        self.out_view = view;
        self
    }

    /// Attach the output's **data-dependent write role** ([`WriteIndex`],
    /// increment 5). A non-scatter op (the common case) never calls this and keeps
    /// [`WriteIndex::Direct`]. The full v1 rule set (index dtype integer, axis in
    /// range, combine legal for the output dtype, scatter ⊥ view/gather, …) is
    /// enforced at plan time by `assert_valid_scatter` once the iteration rank +
    /// operand keys are known.
    #[must_use]
    pub fn with_scatter(mut self, write_index: WriteIndex) -> Self {
        self.write_index = write_index;
        self
    }

    /// Build a **scatter** op (pure assign) — `out[..., index[..., j, ...], ...] =
    /// updates[..., j, ...]` along `axis` (torch `scatter`). Two inputs: `Input(0)`
    /// is the `updates` value, `Input(1)` is the integer `index`; the body is the
    /// identity copy `Input(0)`, written through the [`WriteIndex::ScatterIndexed`]
    /// role with [`WriteCombine::Assign`]. The iteration domain is the updates
    /// shape (a **full-shape** index — the caller keys `Input(1)` dense on every
    /// axis). **Determinism precondition:** unique target indices — on a duplicate
    /// target the store races (last-writer-wins), exactly as bespoke
    /// `indexing/scatter.cu` documents. Bespoke skips an OOB/negative target
    /// ([`OobPolicy::Skip`]).
    #[must_use]
    pub fn scatter(name: &str, dtypes: &[ElementKind], axis: u8, index_dtype: ElementKind) -> Self {
        Self::elementwise(name, 2, dtypes, Expr(ScalarExpr::Input(0))).with_scatter(
            WriteIndex::ScatterIndexed {
                index_operand: 1,
                axis,
                combine: WriteCombine::Assign,
                oob: OobPolicy::Skip,
                index_dtype,
            },
        )
    }

    /// Build a **scatter_add** op — `out[..., index[..., j, ...], ...] +=
    /// updates[..., j, ...]` along `axis` ([`WriteCombine::AtomicAdd`], dup-safe
    /// accumulation). Structurally identical to [`OpDef::scatter`] but the store is
    /// an `atomicAdd`. **Determinism** depends on the value dtype: an INTEGER
    /// output accumulates order-independently (deterministic, ships
    /// unconditionally); a FLOATING output is run-to-run non-deterministic (ships
    /// as the gated variant, with the gather-sum default as the base — see
    /// `baracuda_cuda_emit::cuda`). Bespoke `indexing/index_add.cu`
    /// (`scatter_add`)/[`OobPolicy::Skip`].
    #[must_use]
    pub fn scatter_add(
        name: &str,
        dtypes: &[ElementKind],
        axis: u8,
        index_dtype: ElementKind,
    ) -> Self {
        Self::elementwise(name, 2, dtypes, Expr(ScalarExpr::Input(0))).with_scatter(
            WriteIndex::ScatterIndexed {
                index_operand: 1,
                axis,
                combine: WriteCombine::AtomicAdd,
                oob: OobPolicy::Skip,
                index_dtype,
            },
        )
    }

    /// Build an **index_add** op — `dst[..., idx[j], ...] += src[..., j, ...]`
    /// along `axis`, where `idx` is a **1-D** index of length `src.shape[axis]`.
    /// Structurally identical to [`OpDef::scatter_add`] (same `Input(0)` copy
    /// through an `AtomicAdd` scatter); the ONLY difference is the caller keys
    /// `Input(1)` as a 1-D index that **broadcasts on every axis except `axis`** —
    /// so the emitted index offset degenerates to `c{axis}·stride`, exactly the
    /// bespoke `index_add` 1-D lookup. Same integer-vs-FP determinism split as
    /// `scatter_add`. Bespoke `indexing/index_add.cu`/[`OobPolicy::Skip`].
    #[must_use]
    pub fn index_add(
        name: &str,
        dtypes: &[ElementKind],
        axis: u8,
        index_dtype: ElementKind,
    ) -> Self {
        Self::scatter_add(name, dtypes, axis, index_dtype)
    }

    /// Build a **bincount** op — `out[x[i]] += 1` (the integer-count representative
    /// of the ATOMIC_HISTOGRAM family). ONE input `Input(0)` = the integer data
    /// `x` (dtype `index_dtype`, `I32`/`I64`), which is ALSO the index operand
    /// (a scatter's index selects the destination, so an input indexing itself is
    /// legal here); the body is the constant increment `1`, written through an
    /// [`WriteCombine::AtomicAdd`] scatter into the `I32` counts output (`axis 0`).
    /// INTEGER atomic-add ⇒ order-independent ⇒ **deterministic, ships
    /// unconditionally**. OOB (`x[i] < 0 || x[i] >= num_bins`) is skipped — bespoke
    /// `sort/histogram.cu` `bincount`. (Float `histogram` = an elementwise
    /// bin-index map — `floor((x-lo)·scale)` clamped, expressible today — composed
    /// with this bincount; the computed-bin scatter is a follow-up.)
    #[must_use]
    pub fn bincount(name: &str, index_dtype: ElementKind) -> Self {
        // Input 0 = x (integer); accepted key dtype is the index dtype. Output is
        // an I32 count (hetero out); the stored value is the constant `1`.
        Self {
            out_dtype: Some(ElementKind::I32),
            ..Self::elementwise(name, 1, &[index_dtype], Expr(ScalarExpr::Const(1.0)))
        }
        .with_scatter(WriteIndex::ScatterIndexed {
            index_operand: 0,
            axis: 0,
            combine: WriteCombine::AtomicAdd,
            oob: OobPolicy::Skip,
            index_dtype,
        })
    }
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn view_default_is_identity() {
        assert_eq!(View::default(), View::Identity);
        assert!(View::Identity.is_identity());
        assert!(!View::Permute { perm: vec![1, 0] }.is_identity());
    }

    #[test]
    fn existing_constructors_are_view_free() {
        // Back-compat: every current OpDef builds with empty `views`.
        let ew = OpDef::elementwise("relu", 1, &[ElementKind::F32], input(0).relu());
        assert!(ew.views.is_empty());
        let red = OpDef::reduction("sum", 1, &[ElementKind::F32], input(0), ReduceOp::Sum);
        assert!(red.views.is_empty());
    }

    #[test]
    fn base_offset_default_is_zero() {
        assert_eq!(BaseOffset::default(), BaseOffset::Zero);
        assert!(BaseOffset::Zero.is_zero());
        assert!(!BaseOffset::Runtime.is_zero());
    }

    #[test]
    fn existing_constructors_are_offset_free() {
        // Back-compat (BASE_OFFSET SLICE): every current OpDef builds with empty
        // `base_offsets` + `out_base_offset == Zero` — byte-identical emission.
        let ew = OpDef::elementwise("relu", 1, &[ElementKind::F32], input(0).relu());
        assert!(ew.base_offsets.is_empty());
        assert_eq!(ew.out_base_offset, BaseOffset::Zero);
        let red = OpDef::reduction("sum", 1, &[ElementKind::F32], input(0), ReduceOp::Sum);
        assert!(red.base_offsets.is_empty());
        assert_eq!(red.out_base_offset, BaseOffset::Zero);
        let g = OpDef::gather(
            "g",
            &[ElementKind::F32],
            0,
            OobPolicy::Skip,
            ElementKind::I32,
        );
        assert!(g.base_offsets.is_empty());
        assert_eq!(g.out_base_offset, BaseOffset::Zero);
    }

    #[test]
    fn with_base_offsets_sets_per_operand_offsets() {
        // A two-input op with a Runtime input offset + a Runtime output offset —
        // the rope odd-lane shape.
        let op = OpDef::elementwise("rope_odd", 2, &[ElementKind::F32], input(0))
            .with_base_offsets(
                vec![BaseOffset::Runtime, BaseOffset::Zero],
                BaseOffset::Runtime,
            );
        assert_eq!(op.base_offsets, vec![BaseOffset::Runtime, BaseOffset::Zero]);
        assert_eq!(op.out_base_offset, BaseOffset::Runtime);
    }

    // cfg-gated: the debug_assert compiles OUT under --release — ungated,
    // `cargo test --release` would red on "test did not panic". The
    // release-safe G1 arity cover is `assert_valid_offsets`'s own assert_eq!
    // (plan gate), tested via the struct-literal bypass in cuda.rs.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "base_offsets.len() must equal n_inputs")]
    fn with_base_offsets_arity_mismatch_panics_in_debug() {
        // Debug-assert catches a generator bug at catalog-build time (len != n_inputs).
        let _ = OpDef::elementwise("bad", 2, &[ElementKind::F32], input(0))
            .with_base_offsets(vec![BaseOffset::Runtime], BaseOffset::Zero);
    }

    #[test]
    fn existing_constructors_have_uniform_out_dtype() {
        // Back-compat (increment 0b): every pre-existing constructor sets
        // out_dtype = None (output dtype == key dtype) — zero behavior change.
        let ew = OpDef::elementwise("relu", 1, &[ElementKind::F32], input(0).relu());
        assert_eq!(ew.out_dtype, None);
        let red = OpDef::reduction("sum", 1, &[ElementKind::F32], input(0), ReduceOp::Sum);
        assert_eq!(red.out_dtype, None);
        let rr = OpDef::row_reduce(
            "rms",
            1,
            &[ElementKind::F32],
            vec![ReduceStage {
                pre: ScalarExpr::Input(0),
                op: ReduceOp::Mean,
            }],
            reduced(0),
        );
        assert_eq!(rr.out_dtype, None);
        let mm = OpDef::contraction(
            "mm",
            &[ElementKind::F32],
            ContractionAxes::matmul(),
            reduced(0),
        );
        assert_eq!(mm.out_dtype, None);
    }

    #[test]
    fn elementwise_pred_sets_u8_out_dtype_and_is_cmp_covers_exactly_six() {
        let p = OpDef::elementwise_pred(
            "cmp_lt",
            2,
            &[ElementKind::F32],
            input(0).binary(BinaryOp::CmpLt, input(1)),
        );
        assert_eq!(p.out_dtype, Some(ElementKind::U8));
        assert!(matches!(p.access, Access::Elementwise));
        // is_cmp: exactly the six predicates, nothing else (FmaxIeee/Max etc.
        // must never gain mask-store semantics by drifting into this set).
        for op in [
            BinaryOp::CmpEq,
            BinaryOp::CmpNe,
            BinaryOp::CmpLt,
            BinaryOp::CmpLe,
            BinaryOp::CmpGt,
            BinaryOp::CmpGe,
        ] {
            assert!(op.is_cmp());
        }
        for op in [
            BinaryOp::Max,
            BinaryOp::Min,
            BinaryOp::Pow,
            BinaryOp::Rem,
            BinaryOp::Atan2,
            BinaryOp::Copysign,
            BinaryOp::Nextafter,
            BinaryOp::FmaxIeee,
            BinaryOp::FminIeee,
            BinaryOp::RemTrunc,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::Shl,
            BinaryOp::Shr,
            BinaryOp::LogicalAnd,
            BinaryOp::LogicalOr,
            BinaryOp::LogicalXor,
        ] {
            assert!(!op.is_cmp());
        }
    }

    #[test]
    fn is_int_only_and_is_logical_cover_exactly_the_0c_sets() {
        // is_int_only: exactly the 8 increment-0c ops — no float op may drift
        // into the int lowering path, and no int op may reach a float speller.
        let int_only = [
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::Shl,
            BinaryOp::Shr,
            BinaryOp::LogicalAnd,
            BinaryOp::LogicalOr,
            BinaryOp::LogicalXor,
        ];
        for op in int_only {
            assert!(op.is_int_only(), "{op:?}");
        }
        for op in [
            BinaryOp::Max,
            BinaryOp::Min,
            BinaryOp::Pow,
            BinaryOp::Rem,
            BinaryOp::Atan2,
            BinaryOp::Copysign,
            BinaryOp::Nextafter,
            BinaryOp::FmaxIeee,
            BinaryOp::FminIeee,
            BinaryOp::RemTrunc,
            BinaryOp::CmpEq,
            BinaryOp::CmpNe,
            BinaryOp::CmpLt,
            BinaryOp::CmpLe,
            BinaryOp::CmpGt,
            BinaryOp::CmpGe,
        ] {
            assert!(!op.is_int_only(), "{op:?}");
        }
        // is_logical: exactly the three 0/1-normalizing ops (U8-only set) —
        // the bitwise ops must NOT gain the U8-only restriction, and the
        // logical ops must NOT silently widen to I32/I64.
        for op in [
            BinaryOp::LogicalAnd,
            BinaryOp::LogicalOr,
            BinaryOp::LogicalXor,
        ] {
            assert!(op.is_logical(), "{op:?}");
        }
        for op in [
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::Shl,
            BinaryOp::Shr,
        ] {
            assert!(!op.is_logical(), "{op:?}");
        }
    }

    #[test]
    fn with_views_sets_per_input_views() {
        let op = OpDef::elementwise("add_t", 2, &[ElementKind::F32], input(0) + input(1))
            .with_views(vec![View::Permute { perm: vec![1, 0] }, View::Identity]);
        assert_eq!(op.views.len(), 2);
        assert_eq!(op.views[0], View::Permute { perm: vec![1, 0] });
        assert!(op.views[1].is_identity());
    }

    #[test]
    fn permute_validity() {
        assert!(View::Permute { perm: vec![1, 0] }.is_valid(2));
        assert!(
            View::Permute {
                perm: vec![2, 0, 1]
            }
            .is_valid(3)
        );
        assert!(!View::Permute { perm: vec![0, 1] }.is_valid(3)); // wrong length
        assert!(!View::Permute { perm: vec![0, 0] }.is_valid(2)); // duplicate axis
        assert!(!View::Permute { perm: vec![0, 5] }.is_valid(2)); // out-of-range axis
        assert!(View::Identity.is_valid(4));
        assert!(
            View::Broadcast {
                bcast: AxisMask::EMPTY
            }
            .is_valid(4)
        );
        assert!(View::Reshape { producer_rank: 2 }.is_valid(3));
    }

    // ---- increment 4: gather constructor shapes ----

    #[test]
    fn gather_constructor_builds_the_indexed_read_role() {
        let op = OpDef::gather(
            "gather",
            &[ElementKind::F32],
            1,
            OobPolicy::Skip,
            ElementKind::I64,
        );
        assert_eq!(op.n_inputs, 2);
        assert_eq!(op.n_outputs(), 1);
        // Body is the identity copy of the gathered data operand.
        assert_eq!(op.body, ScalarExpr::Input(0));
        // read_index[0] is the Indexed role; input 1 (the index tensor) is Direct.
        assert_eq!(
            op.read_index[0],
            ReadIndex::Indexed {
                index_operand: 1,
                axis: 1,
                oob: OobPolicy::Skip,
                index_dtype: ElementKind::I64,
            }
        );
        assert!(op.read_index[1].is_direct());
    }

    #[test]
    fn embedding_constructor_is_axis0_zerofill() {
        // embedding zeros the OOB / negative row (bespoke) — ZeroFill on axis 0.
        let op = OpDef::embedding("emb", &[ElementKind::F32], ElementKind::I32);
        match op.read_index[0] {
            ReadIndex::Indexed {
                axis,
                oob,
                index_dtype,
                ..
            } => {
                assert_eq!(axis, 0);
                assert_eq!(oob, OobPolicy::ZeroFill);
                assert_eq!(index_dtype, ElementKind::I32);
            }
            ReadIndex::Direct => panic!("embedding input 0 must be Indexed"),
        }
    }

    #[test]
    fn index_free_op_has_empty_read_index() {
        // Back-compat: every plain constructor leaves read_index empty.
        let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
        assert!(op.read_index.is_empty());
    }

    // ---- increment 5: scatter constructor shapes ----

    #[test]
    fn scatter_constructor_is_assign() {
        let op = OpDef::scatter("scatter", &[ElementKind::F32], 1, ElementKind::I64);
        assert_eq!(op.n_inputs, 2);
        assert_eq!(op.n_outputs(), 1);
        // Body is the identity copy of the updates operand.
        assert_eq!(op.body, ScalarExpr::Input(0));
        assert_eq!(
            op.write_index,
            WriteIndex::ScatterIndexed {
                index_operand: 1,
                axis: 1,
                combine: WriteCombine::Assign,
                oob: OobPolicy::Skip,
                index_dtype: ElementKind::I64,
            }
        );
        // Scatter is a WRITE role — read_index stays empty (byte-identical reads).
        assert!(op.read_index.is_empty());
    }

    /// `is_integer_kind` documents itself as a mirror of `plan::is_int_dtype`; this checks the
    /// mirror over EVERY dtype instead of the two the other tests happen to use. It was 4 of 11:
    /// an integer `AtomicAdd` into u32/u64/i16/u16/i4/u4/b1 was classed as a floating-point atomic
    /// add and routed to the non-deterministic variant.
    #[test]
    fn atomic_add_integer_classification_matches_plan_for_every_dtype() {
        for dt in ElementKind::ALL {
            assert_eq!(
                WriteCombine::AtomicAdd.is_fp_atomic_add(dt),
                !crate::plan::is_int_dtype(dt),
                "{dt:?}: ir::is_integer_kind and plan::is_int_dtype disagree"
            );
        }
        // Only AtomicAdd is order-dependent at all.
        for c in [
            WriteCombine::Assign,
            WriteCombine::AtomicMax,
            WriteCombine::AtomicMin,
        ] {
            for dt in ElementKind::ALL {
                assert!(!c.is_fp_atomic_add(dt), "{c:?} {dt:?}");
            }
        }
    }

    #[test]
    fn scatter_add_and_index_add_are_atomic_add() {
        let sa = OpDef::scatter_add("scatter_add", &[ElementKind::F32], 0, ElementKind::I32);
        let (_, _, sc, _, _) = sa.write_index.scatter().expect("scatter role");
        assert_eq!(sc, WriteCombine::AtomicAdd);
        // FP scatter_add is the non-deterministic case.
        assert!(sc.is_fp_atomic_add(ElementKind::F32));
        // Integer scatter_add accumulates order-independently ⇒ deterministic.
        assert!(!sc.is_fp_atomic_add(ElementKind::I32));
        // index_add is scatter_add with a 1-D index (same role).
        let ia = OpDef::index_add("index_add", &[ElementKind::F32], 0, ElementKind::I32);
        assert_eq!(ia.write_index, sa.write_index);
    }

    #[test]
    fn bincount_is_const1_atomic_add_into_i32() {
        let op = OpDef::bincount("bincount", ElementKind::I64);
        assert_eq!(op.n_inputs, 1);
        assert_eq!(op.body, ScalarExpr::Const(1.0));
        // Hetero out: i64 data key, i32 counts.
        assert_eq!(op.out_dtype, Some(ElementKind::I32));
        match op.write_index {
            WriteIndex::ScatterIndexed {
                index_operand,
                combine,
                index_dtype,
                ..
            } => {
                // The lone input indexes itself (a scatter's index selects the dst).
                assert_eq!(index_operand, 0);
                assert_eq!(combine, WriteCombine::AtomicAdd);
                assert_eq!(index_dtype, ElementKind::I64);
                // Integer counts ⇒ deterministic.
                assert!(!combine.is_fp_atomic_add(ElementKind::I32));
            }
            WriteIndex::Direct => panic!("bincount must be a scatter"),
        }
    }

    #[test]
    fn non_scatter_op_is_write_direct() {
        // Back-compat: every plain constructor leaves write_index Direct.
        let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
        assert!(op.write_index.is_direct());
    }
}

#[cfg(test)]
mod reduction_axes_tests {
    use super::*;

    /// ⚠️ **The `Contraction` ruling's PREMISE, pinned at COMPILE TIME.**
    ///
    /// The caller-facing shape table says a `Contraction` is always computed.
    /// That holds because the variant carries **no operator field** — `accum` is
    /// an accumulation *precision* policy, so the K-fold cannot be anything but a
    /// sum over products, and §6.16-0011 crosses arithmetic whatever the epilogue
    /// does.
    ///
    /// **The destructure below has no `..` rest pattern.** Adding a field to
    /// `Access::Contraction` — an `op: ReduceOp` above all — **fails to compile
    /// here**, and that is the one change which would make the ruling false.
    ///
    /// A doc row asserting "always computed" with nothing watching its premise is
    /// the shape this crate spent 2026-09-06 removing: an invariant accurate,
    /// cross-checked and unenforced. ⚠️ **`Access` is `#[non_exhaustive]`, so only
    /// an IN-CRATE test can hold this** — an integration test needs a wildcard arm
    /// and would keep passing silently.
    ///
    /// # ⚠️ What this actually buys, measured rather than claimed
    ///
    /// **Adding a field to `Contraction` was ALREADY a compile error without this
    /// test.** Measured by applying the mutation: **3× `E0063` from the crate's
    /// existing construction sites**, plus **1× `E0027`** here.
    ///
    /// **So this does not DETECT the change — it ROUTES the person fixing it.**
    /// The `E0063` errors say *"missing field in initializer"* and their obvious
    /// repair is to pass a value at each site and move on, with **nothing
    /// anywhere saying the caller-facing table's ruling has just become false.**
    /// `E0027` lands on a pattern whose doc says exactly that.
    ///
    /// **Stated because "mutation-proven" would have been true and misleading**:
    /// the guard fires, and it is not the reason the build breaks.
    ///
    /// # ⚠️ THIS ROUTING HAS A SILENT OFF-SWITCH — and you may be about to use it
    ///
    /// **Adding `..` to the pattern below turns it off, and nothing anywhere says
    /// so.** That is the obvious repair for someone mid-refactor who wants the
    /// build back, and it is indistinguishable from tidying. **If you added `..`
    /// here, you did not fix this test — you deleted it.**
    ///
    /// # ⚠️ AND WHAT THIS GUARD CANNOT SEE AT ALL
    ///
    /// It binds `accum: _`. **It pins `Contraction`'s FIELD LIST, never
    /// `AccumSpec`'s CONTENTS** — and `AccumSpec`'s own doc forecasts growth:
    /// *"Tensor-core/TF32 policies join as variants."*
    ///
    /// **Measured 2026-09-09 at `098c3847`, by adding `AccumSpec::MaxAccumulate` —
    /// a variant that would make the `Contraction` ruling FALSE:**
    ///
    /// ```text
    /// build errors   0
    /// clippy -D      0
    /// test failures  0        <- including this test
    /// ```
    ///
    /// ⚠️ **THE MUTATION THAT IS A COMPILE ERROR IS THE ONE NOBODY MAKES BY
    /// ACCIDENT; THE MUTATION THAT COMPILES IS THE ONE THAT SHIPS.** The Claim
    /// Auditor's phrasing, and forcing the first told me nothing about the second
    /// while feeling exactly like proof.
    #[test]
    fn a_contraction_cannot_express_a_non_sum_fold() {
        fn is_contraction(a: &Access) -> bool {
            match a {
                // No `..`. The pattern IS the detector.
                Access::Contraction {
                    axes: _,
                    accum: _,
                    epilogue: _,
                } => true,
                _ => false,
            }
        }

        let contraction = Access::Contraction {
            axes: ContractionAxes::matmul(),
            accum: AccumSpec::WideFloat,
            epilogue: reduced(0).0,
        };
        assert!(
            is_contraction(&contraction),
            "the exhaustive destructure above is the assertion; this call is what              keeps it compiled rather than dead"
        );

        // Control: the fold-shaped variants DO carry an operator, which is the
        // property that makes them classifiable and this one not.
        let scan = Access::Scan {
            op: ReduceOp::Max,
            axis: 0,
            reverse: false,
            exclusive: false,
            pre: input(0).0,
            post: reduced(0).0,
        };
        assert!(
            !is_contraction(&scan),
            "control: `is_contraction` must DISCRIMINATE -- without this it could              answer true for everything and the destructure would still compile"
        );
    }

    /// **`AccumSpec` must stay a PRECISION policy — the `Contraction` ruling
    /// rests on it, and today nothing anywhere would notice it changing.**
    ///
    /// The caller-facing table says `Access::Contraction` is ALWAYS COMPUTED.
    /// [`a_contraction_cannot_express_a_non_sum_fold`] pins that variant's FIELD
    /// LIST; its own doc records that it binds `accum: _` and so cannot see this
    /// enum's CONTENTS. **This is the guard for that blind spot.**
    ///
    /// # Why this DETECTS rather than routes — measured, not hoped
    ///
    /// The sibling guard is honest that it only ROUTES: adding a field to
    /// `Contraction` was already a compile error at three construction sites, so
    /// the build breaks with or without it. **The mutation this enum's own doc
    /// PROMISES is the opposite shape.** Measured at `dbb1b1dc` by adding a
    /// second `AccumSpec` variant with this test absent:
    ///
    /// ```text
    /// build errors   0
    /// clippy -D      0
    /// test failures  0
    /// ```
    ///
    /// **Zero. `AccumSpec` is CONSTRUCTED in three places and MATCHED in none**
    /// (control: 24 `match ` in this file, so a search for one can see them).
    /// With this test present the same mutation yields **exactly one** error —
    /// `E0004`, here — and nothing else. **That difference is the whole claim.**
    ///
    /// ⚠️ **THE MUTATION THAT IS A COMPILE ERROR IS THE ONE NOBODY MAKES BY
    /// ACCIDENT; THE MUTATION THAT COMPILES IS THE ONE THAT SHIPS.** And this
    /// enum forecasts precisely that one, four lines above its own variant:
    /// *"Tensor-core/TF32 policies join as variants with honest contract flips."*
    /// **A forecast change, with no detector, under a ruling that depends on it.**
    ///
    /// # ⚠️ THIS BROKE YOUR BUILD. READ THIS BEFORE ADDING AN ARM.
    ///
    /// It fires ONCE, at a design change — a checkpoint, not an alarm in normal
    /// operation. Which change you are making decides the repair, and the two are
    /// not the same size:
    ///
    /// - **A PRECISION policy** (TF32, tensor-core — what the doc forecasts):
    ///   **add the arm and move on. The ruling still holds.**
    /// - **Anything that changes the OPERATOR**: ⚠️ **the caller-facing table's
    ///   `Access::Contraction ALWAYS COMPUTED` row is now FALSE**, and it and
    ///   everything routing off it must change.
    ///
    /// **`_ => {}` is not a repair — it deletes this test**, which is the same
    /// off-switch the sibling guard documents for its own `..`.
    ///
    /// `AccumSpec` is `#[non_exhaustive]`, so only an IN-CRATE match can hold
    /// this: an integration test needs a wildcard and would keep passing silently.
    #[test]
    fn accumspec_is_a_precision_policy_and_never_an_operator_choice() {
        fn is_precision_policy(a: &AccumSpec) -> bool {
            // No `_` arm. The exhaustiveness IS the detector.
            match a {
                AccumSpec::WideFloat
                | AccumSpec::Tf32 { .. }
                | AccumSpec::Tf32x3 { .. }
                | AccumSpec::Bf16x3 { .. }
                | AccumSpec::Bf16x6 { .. }
                | AccumSpec::F16Accum { .. }
                | AccumSpec::Fp8FastAccum { .. }
                | AccumSpec::Int32
                | AccumSpec::Int32Sat { .. }
                | AccumSpec::BlockScaled { .. } => true,
            }
        }

        assert!(
            is_precision_policy(&AccumSpec::WideFloat),
            "the exhaustive match above is the assertion; this call is what keeps it \
             compiled rather than dead"
        );
    }

    #[test]
    fn reduction_defaults_to_last_axis_empty_mask() {
        // OpDef::reduction stays the legacy last-axis default: empty mask, no
        // keepdim — byte-identical to before item 03.
        match OpDef::reduction("sum", 1, &[ElementKind::F32], input(0), ReduceOp::Sum).access {
            Access::Reduction {
                op,
                axes,
                keepdim,
                post,
                accum: _,
            } => {
                assert_eq!(op, ReduceOp::Sum);
                assert!(axes.is_empty());
                assert!(!keepdim);
                // Default post is the identity Reduced(0) — byte-identical emission.
                assert_eq!(post, ScalarExpr::Reduced(0));
            }
            other => panic!("expected Access::Reduction, got {other:?}"),
        }
    }

    #[test]
    fn reduction_axes_carries_axis_set_and_keepdim() {
        // Reduce axis 0, keepdim on.
        match OpDef::reduction_axes(
            "mean0",
            1,
            &[ElementKind::F32],
            input(0),
            ReduceOp::Mean,
            AxisMask(0b01),
            true,
        )
        .access
        {
            Access::Reduction {
                op,
                axes,
                keepdim,
                post,
                accum: _,
            } => {
                assert_eq!(op, ReduceOp::Mean);
                assert!(axes.is_set(0));
                assert!(!axes.is_set(1));
                assert!(keepdim);
                assert_eq!(post, ScalarExpr::Reduced(0));
            }
            other => panic!("expected Access::Reduction, got {other:?}"),
        }
    }

    #[test]
    fn reduction_post_carries_the_epilogue_and_defaults_last_axis() {
        // reduction_post: last-axis (empty mask, no keepdim), Prod combiner, and a
        // real Sqrt post over Reduced(0) — the norm2 shape.
        match OpDef::reduction_post(
            "norm2",
            1,
            &[ElementKind::F32],
            input(0).unary(UnaryOp::Sqr),
            ReduceOp::Sum,
            reduced(0).sqrt(),
        )
        .access
        {
            Access::Reduction {
                op,
                axes,
                keepdim,
                post,
                accum: _,
            } => {
                assert_eq!(op, ReduceOp::Sum);
                assert!(axes.is_empty());
                assert!(!keepdim);
                assert_eq!(
                    post,
                    ScalarExpr::Unary(UnaryOp::Sqrt, Box::new(ScalarExpr::Reduced(0)))
                );
            }
            other => panic!("expected Access::Reduction, got {other:?}"),
        }
    }

    #[test]
    fn prod_is_a_distinct_combiner() {
        match OpDef::reduction("p", 1, &[ElementKind::F32], input(0), ReduceOp::Prod).access {
            Access::Reduction { op, .. } => assert_eq!(op, ReduceOp::Prod),
            other => panic!("expected Access::Reduction, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod dag_tests {
    use super::*;

    fn ipt(i: u8) -> ScalarExpr {
        ScalarExpr::Input(i)
    }
    fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
        ScalarExpr::Mul(Box::new(a), Box::new(b))
    }
    fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
        ScalarExpr::Add(Box::new(a), Box::new(b))
    }

    /// Find the single node matching `pred`, asserting there is exactly one.
    fn only<F: Fn(&DagNode) -> bool>(dag: &ExprDag, pred: F) -> NodeId {
        let hits: Vec<NodeId> = (0..dag.len() as NodeId)
            .filter(|&i| pred(dag.node(i)))
            .collect();
        assert_eq!(
            hits.len(),
            1,
            "expected exactly one matching node, got {hits:?}"
        );
        hits[0]
    }

    #[test]
    fn diamond_shares_one_interior_with_two_consumers() {
        // g = a*b; out = g + g. The two structurally-identical Mul subtrees must
        // collapse to ONE node with consumers == 2.
        let g = mul(ipt(0), ipt(1));
        let dag = ExprDag::from_expr(&add(g.clone(), g));
        assert_eq!(dag.len(), 4, "Input0, Input1, Mul, Add — Mul stored once");
        let m = only(&dag, |n| matches!(n, DagNode::Mul(..)));
        assert_eq!(
            dag.consumers(m),
            2,
            "the shared Mul feeds both Add operands"
        );
        // Its two operands are the same interior value; the Add references it twice.
        assert!(matches!(dag.node(dag.root()), DagNode::Add(a, b) if a == b));
    }

    #[test]
    fn same_parent_twice_still_counts_as_shared() {
        // x*x = Mul(Input0, Input0): one Input0 node, consumers == 2, and the Mul's
        // two children are the SAME id (a leaf — hoisting is the emitter's call).
        let dag = ExprDag::from_expr(&mul(ipt(0), ipt(0)));
        assert_eq!(dag.len(), 2, "Input0 stored once + the Mul");
        let i0 = only(&dag, |n| matches!(n, DagNode::Input(0)));
        assert_eq!(dag.consumers(i0), 2);
        assert!(dag.node(i0).is_leaf());
        assert!(matches!(dag.node(dag.root()), DagNode::Mul(a, b) if a == b));
    }

    #[test]
    fn pure_chain_has_all_unit_consumers_and_round_trips() {
        // relu(a + b) * c — no repeats: every node has one consumer, and the DAG
        // reconstructs to the original tree (interning is a value identity).
        let expr = mul(
            ScalarExpr::Unary(UnaryOp::Relu, Box::new(add(ipt(0), ipt(1)))),
            ipt(2),
        );
        let dag = ExprDag::from_expr(&expr);
        for id in 0..dag.len() as NodeId {
            if id != dag.root() {
                assert_eq!(dag.consumers(id), 1, "node {id} is single-use in a chain");
            }
        }
        assert_eq!(dag.to_expr(), expr, "round-trip preserves the expression");
    }

    #[test]
    fn const_interns_by_bits_including_nan() {
        // Two Const(NaN) share one node (NaN-safe by bits), like the e-graph.
        let nan = ScalarExpr::Const(f64::NAN);
        let dag = ExprDag::from_expr(&add(nan.clone(), nan));
        assert_eq!(dag.len(), 2, "one Const(NaN) + the Add");
        let c = only(&dag, |n| matches!(n, DagNode::Const(_)));
        assert_eq!(dag.consumers(c), 2);
        // Distinct constants stay distinct.
        let two = ExprDag::from_expr(&add(ScalarExpr::Const(1.0), ScalarExpr::Const(2.0)));
        assert_eq!(two.len(), 3, "1.0, 2.0, Add — no false merge");
    }

    #[test]
    fn reduced_leaf_shared_but_never_merged_across_indices() {
        // A shared Reduced(0) (the Softmax shape: exp(x - r0) reused) interns once;
        // Reduced(0) and Reduced(1) never merge.
        let r0 = ScalarExpr::Reduced(0);
        let dag = ExprDag::from_expr(&add(r0.clone(), r0));
        let r = only(&dag, |n| matches!(n, DagNode::Reduced(0)));
        assert_eq!(dag.consumers(r), 2);
        assert!(dag.node(r).is_leaf());
        let mixed = ExprDag::from_expr(&add(ScalarExpr::Reduced(0), ScalarExpr::Reduced(1)));
        assert_eq!(
            mixed.len(),
            3,
            "Reduced(0) and Reduced(1) are distinct leaves"
        );
    }

    #[test]
    fn coord_leaf_shared_but_never_merged_across_axes_or_kinds() {
        // A shared Coord(1) (the triu-mask shape: c1 compared and reused)
        // interns once and is a LEAF (never hoisted); Coord(0) and Coord(1)
        // never merge; Coord(i) never merges with Input(i)/Reduced(i)/Param(i)
        // (distinct DagKey kinds).
        let c1 = ScalarExpr::Coord(1);
        let dag = ExprDag::from_expr(&add(c1.clone(), c1));
        assert_eq!(dag.len(), 2, "one Coord(1) + the Add");
        let c = only(&dag, |n| matches!(n, DagNode::Coord(1)));
        assert_eq!(dag.consumers(c), 2);
        assert!(dag.node(c).is_leaf());
        let mixed = ExprDag::from_expr(&add(ScalarExpr::Coord(0), ScalarExpr::Coord(1)));
        assert_eq!(mixed.len(), 3, "Coord(0) and Coord(1) are distinct leaves");
        let kinds = ExprDag::from_expr(&add(
            add(ScalarExpr::Coord(0), ScalarExpr::Input(0)),
            add(ScalarExpr::Reduced(0), ScalarExpr::Param(0)),
        ));
        assert_eq!(
            kinds.len(),
            7,
            "same-index leaves of different kinds never merge"
        );
        // Round-trip: interning is a value identity for Coord bodies too.
        let body = mul(ScalarExpr::Coord(1), ipt(0));
        assert_eq!(ExprDag::from_expr(&body).to_expr(), body);
    }

    #[test]
    fn diamond_chain_stays_linear_not_exponential() {
        // Each level squares the *shared* value: v0 = a*b; v1 = v0*v0; v2 = v1*v1; …
        // A tree would be O(2^k) nodes; the DAG is O(k).
        let mut e = mul(ipt(0), ipt(1));
        for _ in 0..8 {
            e = mul(e.clone(), e);
        }
        let dag = ExprDag::from_expr(&e);
        // 2 inputs + 9 distinct Mul levels = 11 nodes (not 2^8-scale).
        assert_eq!(
            dag.len(),
            11,
            "one node per level, shared — linear in depth"
        );
    }

    #[test]
    fn from_expr_has_one_root_equal_to_root() {
        // Back-compat: the single-body constructor exposes exactly one root, and
        // it equals `root()`.
        let dag = ExprDag::from_expr(&mul(ipt(0), ipt(1)));
        assert_eq!(dag.roots(), &[dag.root()]);
        assert_eq!(dag.roots().len(), 1);
    }

    #[test]
    fn from_exprs_shares_the_dy_load_across_bodies() {
        // mul_backward: da = dy*b, db = dy*a. dy = Input(0) is loaded by BOTH
        // bodies; interned across bodies it is ONE node with consumers == 2 (the
        // cross-body CSE the emitter hoists to a single `tmp`). The two roots are
        // DISTINCT Mul nodes (dy*b != dy*a).
        let da = mul(ipt(0), ipt(2)); // dy*b
        let db = mul(ipt(0), ipt(1)); // dy*a
        let dag = ExprDag::from_exprs(&[&da, &db]);
        // Input0(dy), Input1(a), Input2(b), Mul(dy,b), Mul(dy,a) = 5 nodes.
        assert_eq!(dag.len(), 5, "dy interned once across both bodies");
        let dy = only(&dag, |n| matches!(n, DagNode::Input(0)));
        assert_eq!(dag.consumers(dy), 2, "dy feeds both output bodies");
        assert_eq!(dag.roots().len(), 2, "two output roots");
        assert_ne!(
            dag.roots()[0],
            dag.roots()[1],
            "da and db are distinct nodes"
        );
    }

    #[test]
    fn from_exprs_shares_an_interior_across_bodies() {
        // div_backward shape: da = dy/b; db = -((dy/b)*a/b). The dy/b interior is
        // the ROOT of body 0 AND an interior of body 1 — interned once. Its
        // consumer count reflects the interior reference (from body 1's Mul); the
        // emitter additionally treats a shared root as a use, so it hoists once.
        let dyb = ScalarExpr::Div(Box::new(ipt(0)), Box::new(ipt(2))); // dy/b
        let da = dyb.clone();
        let db = ScalarExpr::Unary(
            UnaryOp::Neg,
            Box::new(ScalarExpr::Div(
                Box::new(mul(dyb.clone(), ipt(1))),
                Box::new(ipt(2)),
            )),
        );
        let dag = ExprDag::from_exprs(&[&da, &db]);
        // Body 0's root is the dy/b Div; it is referenced by body 1's interior
        // (there are two Div nodes total — dy/b and the outer .../b — so we key
        // off root[0] directly rather than the ambiguous "the Div node").
        let dyb_node = dag.roots()[0];
        assert!(
            matches!(dag.node(dyb_node), DagNode::Div(..)),
            "body 0 root is dy/b"
        );
        assert!(
            dag.consumers(dyb_node) >= 1,
            "the shared dy/b interior is referenced by body 1"
        );
    }

    #[test]
    fn from_exprs_single_body_matches_from_expr() {
        // A one-element slice is identical to `from_expr` (single-output stays
        // byte-identical — the emitter's no-regression guarantee).
        let e = mul(ipt(0), ipt(1));
        let a = ExprDag::from_expr(&e);
        let b = ExprDag::from_exprs(&[&e]);
        assert_eq!(a.len(), b.len());
        assert_eq!(a.roots(), b.roots());
        assert_eq!(a.to_expr(), b.to_expr());
    }
}
