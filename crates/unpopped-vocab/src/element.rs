// SPDX-License-Identifier: MIT OR Apache-2.0
//! Element types and trait hierarchy shared across baracuda kernel
//! wrappers.
//!
//! # Trait map
//!
//! [`KernelDtype`] is the **umbrella marker** every kernel-usable dtype
//! implements. It captures the minimum a dtype needs to participate in
//! any kernel: a fixed memory layout ([`DeviceRepr`]), `Copy + 'static`,
//! and a runtime tag ([`ElementKind`]) for dispatch. Phase 28 added
//! `KernelDtype` as a `1.0`-freeze stability prereq — code that wants to
//! accept *any* dtype (sub-byte, FP8, packed-bit) without enumerating
//! sibling traits now has a single bound to reach for.
//!
//! The op-shaped sub-traits all extend [`KernelDtype`]:
//!
//! - [`Element`] — the **plan-shaped** family that participates in the
//!   `<T: Element>`-parameterized elementwise plans
//!   (`UnaryPlan<T, N>`, `BinaryPlan<T, N>`, …). Today: `f16`, `bf16`,
//!   `f32`, [`F32Strict`], `f64`, `i32`, `i64`, [`Bool`], [`Complex64`],
//!   [`Complex128`]. Adds a `type Scalar: ScalarType` projection for the
//!   kernel's α/β scalar type.
//! - [`IntElement`] — sub-byte / byte-packed integer GEMM operand types
//!   ([`S8`], [`U8`], [`S4`], [`U4`]). Distinct trait because the
//!   int-GEMM kernels use an int32 accumulator with float α/β, a
//!   programming model that doesn't share kernel shape with the
//!   elementwise plans.
//! - [`FpElement`] — 8-bit floating-point GEMM operands ([`Fp8E4M3FN`],
//!   [`Fp8E5M2`]). sm_89+ only.
//! - [`BinElement`] — 1-bit packed-byte binary GEMM operands ([`Bin`]).
//!   Distinct programming model (`mma.sync ... .b1.b1.s32.xor.popc`).
//!
//! Three sibling traits cover the auxiliary slot types that don't fit
//! [`KernelDtype`]'s `ElementKind` projection (they have their own kind
//! enum):
//!
//! - [`BiasElement`] — bias broadcast element types accepted by integer
//!   GEMM epilogues. Today: `f32` and `i32`.
//! - [`IndexElement`] — index element types accepted by indexing /
//!   embedding / segment kernel families. Today: `i32` (legacy) and
//!   `i64` (PyTorch default).
//! - [`IndexOutputElement`] — output index dtype produced by
//!   arg-reduction kernels. Today: `u32`, `i32`, `i64`.
//!
//! # When to use which
//!
//! - Reach for [`Element`] when writing a plan parameterized over the
//!   primitive-FP / int / bool / complex family that goes through the
//!   shared `BinaryPlan<T, N>` / `UnaryPlan<T, N>` shape.
//! - Reach for [`IntElement`] / [`FpElement`] / [`BinElement`] when the
//!   plan is one of the sub-byte / packed GEMM families.
//! - Reach for [`KernelDtype`] when you genuinely don't care which
//!   family the dtype belongs to — e.g. a generic "dtype size in bytes"
//!   helper, a telemetry function that just needs the [`ElementKind`]
//!   tag, or a downstream wrapper that wants to accept the union of all
//!   kernel-usable dtypes.
//!
//! `Element` was originally named `CutlassElement` in the
//! `baracuda-cutlass` crate. The rename here unifies the vocabulary
//! across the wider kernel facade — `baracuda-cutlass` keeps the
//! `CutlassElement` name available as a re-export for back-compat.

use crate::DeviceRepr;
use half::{bf16, f16};

mod sealed {
    pub trait Sealed {}
}

mod kerneldtype_sealed {
    pub trait Sealed {}
}

mod scalar_sealed {
    pub trait Sealed {}
}

mod int_sealed {
    pub trait Sealed {}
}

mod fp_sealed {
    pub trait Sealed {}
}

mod bin_sealed {
    pub trait Sealed {}
}

mod bias_sealed {
    pub trait Sealed {}
}

mod index_sealed {
    pub trait Sealed {}
}

mod index_output_sealed {
    pub trait Sealed {}
}

/// Umbrella marker trait for every dtype usable as a kernel input or
/// output.
///
/// The bound captures the three minimum properties a kernel dtype
/// needs: a fixed memory layout ([`DeviceRepr`]) so the host can ship
/// bytes to the device verbatim, `Copy + 'static` so the type can
/// flow through plan / args structs without an `&mut self`, and a
/// runtime tag ([`ElementKind`]) for dispatch.
///
/// `KernelDtype` is **wider** than [`Element`]: it covers the
/// sub-byte / FP8 / packed-bit newtypes (`S4`, `U4`, `S8`, `U8`,
/// `Fp8E4M3FN`, `Fp8E5M2`, `Bin`) that have their own kernel families
/// and don't fit the `<T: Element>` plan shape. Every [`Element`],
/// [`IntElement`], [`FpElement`], and [`BinElement`] type also
/// implements `KernelDtype` (the sibling traits all use it as a
/// supertrait), so a function bounded by `<T: KernelDtype>` accepts
/// any kernel-usable type.
///
/// Sealed because adding a new dtype requires a matching kernel
/// instantiation in `baracuda-kernels-sys`.
///
/// # When to use
///
/// Prefer [`Element`] when you're parameterizing a plan that lives in
/// the elementwise / reduce / scan / norm / loss families — those
/// plan shapes are written against `<T: Element>` and use the
/// `type Scalar` projection. Reach for `KernelDtype` only when you
/// genuinely want the **union** of every kernel dtype (sub-byte +
/// FP8 + packed-bit included) — e.g. a generic dtype-size helper,
/// telemetry function, or downstream wrapper.
pub trait KernelDtype: DeviceRepr + kerneldtype_sealed::Sealed + Copy + 'static {
    /// Runtime tag for this dtype. Stable across the workspace —
    /// keyed by this same enum in [`crate::KernelSku::element`].
    const KIND: ElementKind;
}

/// Sealed marker for the alpha/beta scalar type an [`Element`] uses.
///
/// `f32` for f16/bf16/f32/[`F32Strict`] kernels (epilogue compute runs at
/// f32). `f64` for f64 kernels. Sealed to keep the kernel-side dispatch
/// closed — adding a new scalar type requires shipping new C ABI
/// signatures in the underlying `*-kernels-sys` crate.
pub trait ScalarType: scalar_sealed::Sealed + Copy + Default + PartialEq + 'static {
    /// Discriminant used by the plan layer to dispatch to f32-scalar vs
    /// f64-scalar FFI entry points.
    const IS_F64: bool;

    /// Additive identity (`0.0`). Useful when writing generic code over
    /// `<S: ScalarType>` that needs to initialize accumulators or default
    /// alpha/beta values.
    const ZERO: Self;

    /// Multiplicative identity (`1.0`). Useful when writing generic code
    /// over `<S: ScalarType>` that needs a unit alpha value.
    const ONE: Self;

    /// Convert to `f32`. Used by the plan layer to feed the f32-scalar
    /// FFI dispatchers when `IS_F64` is `false` (round-trip is lossless
    /// because the underlying type IS `f32` in that branch). When called
    /// on the `f64` impl this is a narrowing cast — only callers that
    /// gate on `IS_F64 == false` should reach it.
    #[doc(hidden)]
    fn to_f32(self) -> f32;

    /// Convert to `f64`. Used by the plan layer to feed the f64-scalar
    /// FFI dispatchers when `IS_F64` is `true`. Lossless from both
    /// underlying types.
    #[doc(hidden)]
    fn to_f64(self) -> f64;

    /// Convert from `f32`. Lossless for the `f32` impl, widening for the
    /// `f64` impl. Use this instead of `as` casts when writing generic
    /// code over `<S: ScalarType>` — `S::from_f32(0.5)` works regardless
    /// of which scalar type is bound.
    fn from_f32(x: f32) -> Self;
}

impl scalar_sealed::Sealed for f32 {}
impl scalar_sealed::Sealed for f64 {}

impl ScalarType for f32 {
    const IS_F64: bool = false;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_f32(x: f32) -> Self {
        x
    }
}
impl ScalarType for f64 {
    const IS_F64: bool = true;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn from_f32(x: f32) -> Self {
        x as f64
    }
}

/// Element types supported by the kernel facade.
///
/// Sealed to prevent downstream `impl`s — adding a new dtype requires
/// shipping a new kernel instantiation in the corresponding `*-kernels-sys`
/// crate.
///
/// The trait spans three families that share the `<T: Element>`-
/// parameterized plan shape but route through distinct kernel SKUs:
///
/// - **Floating-point**: `f16`, `bf16`, `f32`, [`F32Strict`], `f64`.
///   `f32` reduces through TF32 tensor cores (10-bit mantissa);
///   [`F32Strict`] uses SIMT CUDA cores at full IEEE 754 binary32 with
///   bit-stable results. The `Scalar` projection is `f32` for the
///   16-bit / 32-bit float members and `f64` for `f64`.
/// - **Integer**: `i32`, `i64`. Used for elementwise integer arithmetic
///   (bitwise ops, integer comparison). The `Scalar` projection is
///   `f32` — these types don't participate in α/β-scaled epilogues, so
///   the projection is nominal. Note: [`S8`] / [`U8`] / [`S4`] / [`U4`]
///   are GEMM-only operand types and live on the separate [`IntElement`]
///   trait — they don't implement [`Element`].
/// - **Boolean**: [`Bool`] (1-byte storage, 0/non-zero truthiness).
///   Used for logical ops and as the output type of comparison ops.
///   The `Scalar` projection is `f32` (also nominal).
///
/// Sibling traits [`IntElement`], [`FpElement`], [`BinElement`], and
/// [`BiasElement`] cover GEMM-only / FP8 / packed-bit / bias-broadcast
/// types respectively; those have their own kernel families and don't
/// route through `<T: Element>`-parameterized elementwise plans. The
/// umbrella [`KernelDtype`] supertrait covers the union of `Element`
/// + `IntElement` + `FpElement` + `BinElement`.
///
/// # `KIND` lookup
///
/// `Element` does NOT redeclare `const KIND`; the const is inherited
/// from the [`KernelDtype`] supertrait. This keeps `T::KIND` unambiguous
/// at every call site under `<T: Element>` bounds. Pre-Phase-28 code
/// using the fully-qualified form `<T as Element>::KIND` must update
/// to `<T as KernelDtype>::KIND` (or just plain `T::KIND` which works
/// regardless of which trait bound is in scope).
pub trait Element: KernelDtype + sealed::Sealed {
    /// Scalar type used for the kernel's alpha / beta parameters (and
    /// the epilogue compute type). `f32` for f16/bf16/f32/[`F32Strict`]
    /// — the epilogue runs at f32 to match the F32 accumulator. `f64`
    /// for [`prim@f64`] — the DGEMM path uses an F64 accumulator and
    /// f64 alpha/beta. For integer / [`Bool`] elements the projection
    /// is nominally `f32` (no α/β-scaled epilogue applies).
    type Scalar: ScalarType;
}

impl sealed::Sealed for f16 {}
impl sealed::Sealed for bf16 {}
impl sealed::Sealed for f32 {}
impl sealed::Sealed for F32Strict {}
impl sealed::Sealed for f64 {}
impl sealed::Sealed for i32 {}
impl sealed::Sealed for i64 {}
impl sealed::Sealed for Bool {}

impl Element for f16 {
    type Scalar = f32;
}

impl Element for bf16 {
    type Scalar = f32;
}

/// `f32` GEMM is *declared* to route through TF32 tensor cores — see
/// [`crate::PrecisionGuarantee::math_precision`] (returns
/// [`MathPrecision::Tf32`]). That is a vocabulary statement: Unpopped's IR
/// does not carry it (`AccumSpec` has one variant, `WideFloat`), and the routing
/// is the consuming runtime's. Inputs are full F32; the math instruction
/// reduces to TF32 (10-bit mantissa) and accumulates into F32. Use
/// [`F32Strict`] instead when bit-stable, full-precision IEEE 754
/// binary32 math is required.
impl Element for f32 {
    type Scalar = f32;
}

/// `f64` GEMM via Ampere FP64 tensor cores (DGEMM). Full IEEE 754
/// binary64 inputs, accumulator, and scalars. Analogous to cuBLAS's
/// `CUBLAS_COMPUTE_64F`.
impl Element for f64 {
    type Scalar = f64;
}

/// `i32` as an elementwise kernel input element. Used by the integer
/// arithmetic kernels (bitwise and / or / xor / shift, integer
/// comparison, integer scans). Distinct from [`ElementKind::I32`]'s
/// historical use as an accumulator-only marker for integer GEMMs —
/// here `i32` is a first-class kernel *input* type with an `Element`
/// impl, so the same `BinaryPlan<T, N>` / `UnaryPlan<T, N>` shapes
/// extend to integer arithmetic.
///
/// The `Scalar` projection is `f32` (nominal — integer kernels don't
/// use α/β-scaled epilogues today).
impl Element for i32 {
    type Scalar = f32;
}

/// `i64` as an elementwise kernel input element. Sibling of the `i32`
/// impl above for 64-bit integer arithmetic (PyTorch's default integer
/// tensor dtype). Same kernel families, twice the storage width.
impl Element for i64 {
    type Scalar = f32;
}

/// Boolean as an elementwise kernel input element. Used by the logical
/// op family (`logical_and` / `logical_or` / `logical_xor`) and as the
/// output type of comparison ops. Storage is 1 byte per element via the
/// [`Bool`] wrapper.
///
/// The `Scalar` projection is `f32` (nominal).
impl Element for Bool {
    type Scalar = f32;
}

impl sealed::Sealed for Complex64 {}
impl sealed::Sealed for Complex128 {}

/// Single-precision complex (interleaved real/imag pair of `f32`) as an
/// elementwise kernel input element. Used by the FFT family (`fft`,
/// `ifft`, `rfft` output / `irfft` input, etc.) for spectrum-domain
/// tensors. The `Scalar` projection is `f32` (matches the real width).
impl Element for Complex64 {
    type Scalar = f32;
}

/// Double-precision complex (interleaved real/imag pair of `f64`) as an
/// elementwise kernel input element. Sibling to [`Complex64`]; the
/// `Scalar` projection is `f64`.
impl Element for Complex128 {
    type Scalar = f64;
}

// ============================================================================
// Boolean element type — implements Element directly
// ============================================================================

/// Boolean element marker. `#[repr(transparent)]` wrapper around `u8`
/// (1-byte storage).
///
/// Truthiness convention follows PyTorch / NumPy: `0` is false; **any**
/// non-zero byte is true. Kernels that consume `Bool` operands normalize
/// the input to `0` or `1` before applying the logical op so the result
/// is always strictly `0` or `1`. The wrapper is `#[repr(transparent)]`
/// over `u8`, so a `DeviceBuffer<u8>` (byte substrate) can be
/// reinterpreted as a `DeviceBuffer<Bool>` via `view_as` without
/// copying.
///
/// Used as the element type of comparison-op output tensors (`eq`, `gt`,
/// …) and as the input element type for the logical-op family
/// (`logical_and`, `logical_or`, `logical_xor`). Implements [`Element`]
/// so the same `BinaryPlan<T, N>` / `UnaryPlan<T, N>` shapes extend to
/// boolean tensors.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(pub u8);

impl Bool {
    /// Build a [`Bool`] from a Rust `bool`. `true` becomes `1`, `false`
    /// becomes `0`.
    #[inline]
    pub const fn new(b: bool) -> Self {
        Self(b as u8)
    }

    /// Convert to a Rust `bool` using the PyTorch convention: any
    /// non-zero byte is true.
    #[inline]
    pub const fn to_bool(self) -> bool {
        self.0 != 0
    }
}

// SAFETY: Bool is #[repr(transparent)] around u8, which is DeviceRepr.
// Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for Bool {}

// ============================================================================
// Complex element types — implements Element directly
// ============================================================================

/// Single-precision complex element. `#[repr(C)]` struct of two `f32`
/// fields (real, imag) — ABI-compatible with cuFFT's `cufftComplex`
/// (which is itself an alias for CUDA's `float2`), with NumPy's
/// `complex64`, and with PyTorch's `torch.complex64`.
///
/// Used by the FFT op family (Milestone 6.4) as the element type for
/// spectrum-domain tensors. Complex arithmetic is not a kernel concern
/// at this layer — Rust callers build / inspect complex values via the
/// `re` / `im` fields and pass `DeviceBuffer<Complex64>` directly to
/// the FFT plans, which reinterpret them as `cufftComplex` over the
/// FFI boundary.
///
/// Layout invariant: `Complex64 { re, im }` and `cufftComplex { x, y }`
/// share identical byte storage on every platform CUDA supports
/// (`(f32, f32)` is 8-byte aligned, naturally padded). A
/// `DeviceBuffer<Complex64>` can be reinterpreted as a
/// `DeviceBuffer<cufftComplex>` via `view_as` without copying.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex64 {
    /// Real component.
    pub re: f32,
    /// Imaginary component.
    pub im: f32,
}

impl Complex64 {
    /// Build a `Complex64` from real and imaginary `f32` parts.
    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// Double-precision complex element. `#[repr(C)]` struct of two `f64`
/// fields — ABI-compatible with cuFFT's `cufftDoubleComplex`, NumPy's
/// `complex128`, and PyTorch's `torch.complex128`. Sibling to
/// [`Complex64`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex128 {
    /// Real component.
    pub re: f64,
    /// Imaginary component.
    pub im: f64,
}

impl Complex128 {
    /// Build a `Complex128` from real and imaginary `f64` parts.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

// SAFETY: Complex64 / Complex128 are #[repr(C)] structs of two FP fields
// each, with no padding (8-byte and 16-byte natural alignment), so they
// satisfy DeviceRepr's invariants (no uninitialized bytes, no host-side
// resource handles, byte-for-byte transferable between host and device).
unsafe impl DeviceRepr for Complex64 {}
unsafe impl DeviceRepr for Complex128 {}

// ============================================================================
// Integer element family — sibling to Element
// ============================================================================

/// Signed 8-bit integer element marker. `#[repr(transparent)]` around
/// `i8`.
///
/// Identical memory layout to `i8`, so a `DeviceBuffer<i8>` (or any byte
/// substrate the caller has) can be reinterpreted as a `DeviceBuffer<S8>`
/// via `view_as` without copying. The wrapper exists to drive kernel
/// selection at the Rust type level: integer GEMM plans parameterized on
/// `S8` route the launch through the signed int8 tensor-core kernels.
///
/// Numerical contract: int8 inputs, int32 accumulator, float alpha/beta
/// scaling, saturating round-to-nearest cast back to int8 on store.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct S8(pub i8);

/// Unsigned 8-bit integer element marker. `#[repr(transparent)]` around
/// `u8`.
///
/// Identical memory layout to `u8`, so a `DeviceBuffer<u8>` (byte
/// substrate) can be reinterpreted as a `DeviceBuffer<U8>` (quantized
/// GEMM operand) via `view_as` without copying. The wrapper exists to
/// disambiguate "byte buffer" from "quantized operand" at the Rust type
/// level — a `DeviceBuffer<U8>` is unambiguously a GEMM operand,
/// `DeviceBuffer<u8>` stays a byte-storage abstraction.
///
/// Numerical contract: same as [`S8`] except the multiply operands are
/// unsigned. The accumulator is still int32 and alpha/beta are still
/// float; saturating cast at store clamps to `[0, 255]`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U8(pub u8);

// SAFETY: S8 / U8 are #[repr(transparent)] around i8 / u8, which are
// both DeviceRepr. Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for S8 {}
unsafe impl DeviceRepr for U8 {}

/// Signed 4-bit integer element marker — **packed-pair storage**.
///
/// `#[repr(transparent)]` around `u8`. One [`S4`] *storage slot* is one
/// byte and holds **two** packed s4 elements: the low nibble is the
/// element at even logical index, the high nibble is the element at
/// odd logical index (along the K axis for A/B operands, along the
/// N axis for D output). Sign-extended to s32 on the GPU side via
/// `((s8)(nibble << 4)) >> 4`.
///
/// A `DeviceBuffer<u8>` of `(M*K)/2` bytes can be reinterpreted as a
/// `DeviceBuffer<S4>` of `(M*K)/2` storage slots via `view_as` without
/// copying — `S4` is byte-storage at the buffer layer, and *element
/// count* lives at the plan-layer descriptor (M / N / K).
///
/// Numerical range per element: `[-8, +7]`. The plan layer
/// (`Int4GemmPlan` in `baracuda-kernels`) takes `M`, `N`, `K` in
/// **element** counts and leading dimensions in **storage-slot
/// (= byte)** counts — `MatrixRef<S4>::ld` therefore equals `K / 2` for
/// row-major A with no padding. `K` must be even (packing is byte-
/// aligned). Routes through Ada Lovelace int4 tensor cores
/// (`mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32`) with
/// S32 accumulation and float `alpha` / `beta` scaling. First landed in
/// baracuda-kernels Phase 2.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct S4(pub u8);

/// Unsigned 4-bit integer element marker — **packed-pair storage**.
///
/// `#[repr(transparent)]` around `u8`. Packing convention is identical
/// to [`S4`] (low nibble = even index, high nibble = odd index); the
/// only difference is zero-extension to s32 on the GPU side
/// (`nibble & 0xF`).
///
/// Numerical range per element: `[0, 15]`. Plan-layer conventions
/// (M/N/K in elements, LDs in storage slots, K even) match [`S4`].
/// Routes through Ada Lovelace int4 tensor cores
/// (`mma.sync.aligned.m16n8k64.row.col.satfinite.s32.u4.u4.s32`) with
/// the same S32 accumulator and `float` α/β family as [`S4`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U4(pub u8);

/// Signed 2-bit integer element marker, **packed four per byte** (`i2`, KISS-CLASSIFY-6.1-0023): element `k` occupies
/// bits `2(k mod 4)` and up of byte `k / 4`, two's complement in `[-2, 1]`, sign-extended on read. A storage type: it has
/// no matrix operation, so it is not an [`IntElement`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct S2(pub u8);

/// Unsigned 2-bit integer element marker (`u2`), packed as [`S2`]; `[0, 3]`, zero-extended on read.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U2(pub u8);

// SAFETY: S2 / U2 are #[repr(transparent)] around u8, which is DeviceRepr.
unsafe impl DeviceRepr for S2 {}
unsafe impl DeviceRepr for U2 {}

impl S2 {
    /// Pack four s2 values, element 0 in the two least-significant bits. Values are masked to their low 2 bits.
    #[inline]
    pub fn pack(v: [i8; 4]) -> Self {
        Self(U2::pack(v.map(|x| x as u8)).0)
    }

    /// The four elements, each sign-extended from its 2 bits.
    #[inline]
    pub fn unpack(self) -> [i8; 4] {
        U2(self.0).unpack().map(|x| (x as i8 ^ 2) - 2)
    }
}

impl U2 {
    /// Pack four u2 values, element 0 in the two least-significant bits. Values are masked to their low 2 bits.
    #[inline]
    pub fn pack(v: [u8; 4]) -> Self {
        Self((v[0] & 3) | ((v[1] & 3) << 2) | ((v[2] & 3) << 4) | ((v[3] & 3) << 6))
    }

    /// The four elements, each in `[0, 3]`.
    #[inline]
    pub fn unpack(self) -> [u8; 4] {
        [0, 2, 4, 6].map(|shift| (self.0 >> shift) & 3)
    }
}

// SAFETY: S4 / U4 are #[repr(transparent)] around u8, which is DeviceRepr.
// Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for S4 {}
unsafe impl DeviceRepr for U4 {}

impl S4 {
    /// Pack two s4 values `[lo, hi]` (each in `[-8, +7]`) into one
    /// storage slot. Values outside the range are masked to their low 4
    /// bits (no saturation — pre-clamp on the caller side if needed).
    #[inline]
    pub fn pack(lo: i8, hi: i8) -> Self {
        Self(((lo as u8) & 0x0F) | (((hi as u8) & 0x0F) << 4))
    }

    /// Unpack into `[low_nibble_as_s4, high_nibble_as_s4]`. Each
    /// returned value is sign-extended from the 4-bit nibble.
    #[inline]
    pub fn unpack(self) -> [i8; 2] {
        let lo = ((self.0 & 0x0F) << 4) as i8 >> 4;
        let hi = (self.0 & 0xF0) as i8 >> 4;
        [lo, hi]
    }
}

impl U4 {
    /// Pack two u4 values `[lo, hi]` (each in `[0, 15]`) into one
    /// storage slot. Values outside the range are masked to their low 4
    /// bits.
    #[inline]
    pub fn pack(lo: u8, hi: u8) -> Self {
        Self((lo & 0x0F) | ((hi & 0x0F) << 4))
    }

    /// Unpack into `[low_nibble, high_nibble]`. Each returned value is
    /// in `[0, 15]`.
    #[inline]
    pub fn unpack(self) -> [u8; 2] {
        [self.0 & 0x0F, (self.0 >> 4) & 0x0F]
    }
}

/// Integer element types supported by the int-GEMM kernel set.
///
/// Sibling trait to [`Element`] (the float family) — kept separate
/// because the kernel-level dispatch, accumulator type (int32 vs f32),
/// and epilogue family differ enough that mixing them through a single
/// trait would smear the type signatures of integer plans.
///
/// Sealed to prevent downstream `impl`s — adding a new int dtype
/// requires shipping new kernel instantiations.
///
/// `KIND` is inherited from the [`KernelDtype`] supertrait. Pre-Phase-28
/// code using `<T as IntElement>::KIND` must update to plain `T::KIND`
/// or `<T as KernelDtype>::KIND`.
pub trait IntElement: KernelDtype + int_sealed::Sealed {}

impl int_sealed::Sealed for S8 {}
impl int_sealed::Sealed for U8 {}
impl int_sealed::Sealed for S4 {}
impl int_sealed::Sealed for U4 {}

impl IntElement for S8 {}
impl IntElement for U8 {}
impl IntElement for S4 {}
impl IntElement for U4 {}

// ============================================================================
// 8-bit floating-point element family — sibling to Element / IntElement
// ============================================================================

/// 8-bit floating-point, E4M3 encoding (1 sign + 4 exponent + 3 mantissa,
/// exponent bias 7).
///
/// `#[repr(transparent)]` around `u8` storage — bit-compatible with
/// `__nv_fp8_storage_t` on the CUDA side and with `float8::F8E4M3` on the
/// host side. A `DeviceBuffer<u8>` (byte substrate) can be reinterpreted
/// as `DeviceBuffer<Fp8E4M3FN>` via `view_as` without copying.
///
/// Numerical range: ±448 (max finite). One NaN encoding only
/// (`S.1111.111`); E4M3 has **no infinities**. The conversion path
/// matches NVIDIA's `__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)`:
/// round-half-to-even, saturating-to-max-finite on overflow.
///
/// Routes through Ada Lovelace FP8 tensor cores
/// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) with F32
/// accumulation and float alpha / beta scaling. First landed in
/// baracuda-kernels Phase 2.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fp8E4M3FN(pub u8);

impl Fp8E4M3FN {
    /// Convert from `f32` using NVIDIA's `SATFINITE` semantics
    /// (round-half-to-even, clamp `|x|` to the E4M3 max-finite `448.0`).
    #[inline]
    pub fn from_f32(x: f32) -> Self {
        Self(float8::F8E4M3::from_f32(x).to_bits())
    }

    /// Convert to `f32`. The E4M3 grid is sparse — the result is one of
    /// 254 finite values (or NaN) on the E4M3 lattice.
    #[inline]
    pub fn to_f32(self) -> f32 {
        float8::F8E4M3::from_bits(self.0).to_f32()
    }
}

// SAFETY: Fp8E4M3FN is #[repr(transparent)] over u8, which is DeviceRepr.
// Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for Fp8E4M3FN {}

/// 8-bit floating-point, E5M2 encoding (1 sign + 5 exponent + 2 mantissa,
/// exponent bias 15).
///
/// `#[repr(transparent)]` around `u8` storage — bit-compatible with
/// `__nv_fp8_storage_t` on the CUDA side and with `float8::F8E5M2` on the
/// host side. A `DeviceBuffer<u8>` (byte substrate) can be reinterpreted
/// as `DeviceBuffer<Fp8E5M2>` via `view_as` without copying.
///
/// Numerical range: ±57344 (max finite). IEEE-style infinity and NaN
/// encodings (unlike [`Fp8E4M3FN`], which has neither). The conversion
/// path matches NVIDIA's
/// `__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2)`:
/// round-half-to-even, saturating-to-max-finite on overflow.
///
/// Routes through Ada Lovelace FP8 tensor cores
/// (`mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32`) with F32
/// accumulation and float alpha / beta scaling.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fp8E5M2(pub u8);

impl Fp8E5M2 {
    /// Convert from `f32`, round-half-to-even. **E5M2 is IEEE-shaped and HAS
    /// infinities (§6.1-0011), so overflow produces one rather than saturating.**
    ///
    /// # Why this does not simply delegate
    ///
    /// `float8` 0.7.0's E5M2 encoder saturates EVERY overflow to the max-finite
    /// `0x7B`, including a literal `f32::INFINITY` — while its own decoder maps
    /// `0x7C` to infinity correctly. Measured 2026-09-02 against `float8` 0.7.0:
    ///
    /// ```text
    /// from_f32(inf)   -> 0x7B -> 57344      from_bits(0x7C).to_f32() -> inf
    /// from_f32(1e30)  -> 0x7B -> 57344      is_infinite(0x7C)        -> false
    /// ```
    ///
    /// The decoder is the half that proves the intent: a deliberately saturating
    /// format would not decode `0x7C` to infinity. So the encoder disagrees with
    /// its own decoder, and delegating to it left this crate holding TWO
    /// contradictory contracts — [`crate::element`] saturating here while
    /// `unpopped`'s oracle emitted `0x7C` on overflow, as IEEE requires. Nothing
    /// caught it because no test called this function.
    ///
    /// Overflow threshold: `|x| >= 61440.0`, the midpoint between max-finite
    /// `57344` and the next power `65536`. **The midpoint itself rounds to
    /// infinity**, not to max-finite — ties-to-even picks the candidate whose
    /// significand ends even, and that is infinity (`00`), not `0x7B` (`11`).
    #[inline]
    pub fn from_f32(x: f32) -> Self {
        // NaN first: it is neither finite nor an overflow, and the upstream
        // encoder spells NaN correctly.
        if x.is_nan() {
            return Self(float8::F8E5M2::from_f32(x).to_bits());
        }
        /// Midpoint between the E5M2 max-finite (57344) and 2^16.
        const OVERFLOW_AT: f32 = 61440.0;
        if x.abs() >= OVERFLOW_AT {
            let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
            return Self(sign | 0x7c);
        }
        // In range: the upstream encoder is correct here, and reusing it keeps
        // the rounding (half-to-even, subnormals) in one place.
        Self(float8::F8E5M2::from_f32(x).to_bits())
    }

    /// Convert to `f32`. The E5M2 grid is sparse — the result is one of
    /// the finite values (or inf / NaN) on the E5M2 lattice.
    #[inline]
    pub fn to_f32(self) -> f32 {
        float8::F8E5M2::from_bits(self.0).to_f32()
    }
}

// SAFETY: Fp8E5M2 is #[repr(transparent)] over u8, which is DeviceRepr.
// Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for Fp8E5M2 {}

/// 8-bit floating-point element types supported by the kernel facade.
///
/// Sibling trait to [`Element`] (which covers f16 / bf16 / f32 /
/// [`F32Strict`] / f64) and to [`IntElement`] (which covers S8 / U8) —
/// kept separate because the FP8 kernel family has its own MMA
/// instruction set (`mma.sync ... .f32.e4m3.e4m3.f32`), arch requirement
/// (sm_89+), and conversion semantics (saturating-to-max-finite vs the
/// int family's saturating-to-INT_MAX).
///
/// Sealed because adding a new FP8 variant requires shipping new kernel
/// instantiations in `baracuda-kernels-sys`.
///
/// `KIND` is inherited from the [`KernelDtype`] supertrait. Pre-Phase-28
/// code using `<T as FpElement>::KIND` must update to plain `T::KIND`
/// or `<T as KernelDtype>::KIND`.
pub trait FpElement: KernelDtype + fp_sealed::Sealed {}

impl fp_sealed::Sealed for Fp8E4M3FN {}
impl fp_sealed::Sealed for Fp8E5M2 {}

impl FpElement for Fp8E4M3FN {}
impl FpElement for Fp8E5M2 {}

// ============================================================================
// Binary element family — sibling to Element / IntElement / FpElement
// ============================================================================

/// 1-bit binary element marker — **packed-byte storage**.
///
/// `#[repr(transparent)]` around `u8`. One [`Bin`] *storage slot* is one
/// byte and holds **eight** packed b1 elements: bit `i` of the byte
/// (LSB = bit 0) is the element at K offset `8 * byte_idx + i`. Packing
/// is along the K axis for A/B operands.
///
/// A `DeviceBuffer<u8>` of `(M*K)/8` bytes can be reinterpreted as a
/// `DeviceBuffer<Bin>` of `(M*K)/8` storage slots via `view_as` without
/// copying.
///
/// Routes through Ampere+ binary tensor cores
/// (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc`) with
/// an **S32 output accumulator**. Unlike the int4 / int8 / FP8
/// families, bin GEMM does **not** quantize its output back to the
/// input element type — the result is the raw popcount accumulator
/// (`popcount(xor(A_row, B_col))` summed over K bytes), surfaced as
/// `i32`. No α / β / bias / activation chain (the popcount programming
/// model doesn't have a meaningful place for them).
///
/// The plan layer ([`Bin` is consumed by `BinGemmPlan` in
/// `baracuda-kernels`) takes `M`, `N`, `K` in **element** counts and
/// leading dimensions in **storage-slot (= byte)** counts —
/// `MatrixRef<Bin>::ld` therefore equals `K / 8` for row-major A with
/// no padding. `K` must be divisible by 8 (packing is byte-aligned).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bin(pub u8);

// SAFETY: Bin is #[repr(transparent)] around u8, which is DeviceRepr.
unsafe impl DeviceRepr for Bin {}

impl Bin {
    /// Pack eight `bool` values `bits[0..8]` into one storage byte.
    /// `bits[i]` becomes bit `i` of the result (LSB-first).
    #[inline]
    pub fn pack(bits: [bool; 8]) -> Self {
        let mut b = 0u8;
        let mut i = 0;
        while i < 8 {
            if bits[i] {
                b |= 1 << i;
            }
            i += 1;
        }
        Self(b)
    }

    /// Unpack one storage byte into eight `bool` values along K (LSB-first).
    #[inline]
    pub fn unpack(self) -> [bool; 8] {
        let b = self.0;
        [
            b & 1 != 0,
            (b >> 1) & 1 != 0,
            (b >> 2) & 1 != 0,
            (b >> 3) & 1 != 0,
            (b >> 4) & 1 != 0,
            (b >> 5) & 1 != 0,
            (b >> 6) & 1 != 0,
            (b >> 7) & 1 != 0,
        ]
    }
}

/// Binary (1-bit) element types supported by the kernel facade.
///
/// Sibling trait to [`Element`] / [`IntElement`] / [`FpElement`] —
/// kept separate because the bin kernel family has a distinct
/// programming model (popcount-based, `D = popcount(xor(A, B))`, no
/// α/β/bias/activation chain) and a non-matching output type (raw
/// `i32` accumulator rather than re-quantized to the input type).
///
/// `KIND` is inherited from the [`KernelDtype`] supertrait. Pre-Phase-28
/// code using `<T as BinElement>::KIND` must update to plain `T::KIND`
/// or `<T as KernelDtype>::KIND`.
pub trait BinElement: KernelDtype + bin_sealed::Sealed {}

impl bin_sealed::Sealed for Bin {}

impl BinElement for Bin {}

/// Bias element types accepted by the int-GEMM bias epilogue family.
///
/// Integer GEMM kernels can broadcast either a per-channel `f32` bias
/// (matching the float bias convention used elsewhere) or a per-channel
/// `i32` bias (matching TensorRT's int8 inference convention). The
/// choice is a compile-time generic on integer plans — `<T, f32>` and
/// `<T, i32>` resolve to distinct kernel SKUs.
///
/// Sealed because the bias-element kernel variants are baked into the
/// `*-kernels-sys` crates at build time.
pub trait BiasElement: DeviceRepr + bias_sealed::Sealed + Copy + 'static {
    /// Runtime tag for this bias element type.
    const KIND: BiasElementKind;
}

impl bias_sealed::Sealed for f32 {}
impl bias_sealed::Sealed for i32 {}

impl BiasElement for f32 {
    const KIND: BiasElementKind = BiasElementKind::F32;
}
impl BiasElement for i32 {
    const KIND: BiasElementKind = BiasElementKind::I32;
}

/// Runtime tag for a [`BiasElement`].
///
/// **Intentionally NOT `#[non_exhaustive]`** — the int-GEMM bias
/// dispatchers exhaustively match `(T::KIND, BT::KIND)` to pick
/// per-bias-dtype kernel SKUs. Adding a new bias dtype (e.g. `f16`
/// for quantized-GEMM) should surface as a build break across every
/// match site so each can wire or reject. New variants are a
/// deliberate breaking-change event.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BiasElementKind {
    /// IEEE 754 binary32 bias broadcast. The conservative default —
    /// matches the float-GEMM bias convention.
    F32,
    /// Signed 32-bit integer bias broadcast. Matches the convention
    /// TensorRT uses for int8 inference (per-channel int32 bias).
    I32,
}

/// Sealed marker trait for index-element types accepted by the
/// indexing / embedding / segment kernel families.
///
/// Phase 11.5 (Fuel team feedback #7): split out as a sibling of
/// [`Element`] so the op-specific plan types produced by the kernel
/// generator (gather / embedding / segment-sum) can dispatch over the
/// index dtype without coupling the value-dtype trait hierarchy. Today's members are `i32` (legacy) and `i64`
/// (PyTorch default). Sealed because new members require a matching
/// FFI entry point in the `*-kernels-sys` crate.
pub trait IndexElement: DeviceRepr + index_sealed::Sealed + Copy + 'static {
    /// Runtime tag for this index element type.
    const KIND: IndexElementKind;
}

impl index_sealed::Sealed for i32 {}
impl index_sealed::Sealed for i64 {}

impl IndexElement for i32 {
    const KIND: IndexElementKind = IndexElementKind::I32;
}
impl IndexElement for i64 {
    const KIND: IndexElementKind = IndexElementKind::I64;
}

/// Runtime tag for an [`IndexElement`]. `i32` is the legacy default;
/// `i64` was added in Phase 11.5 to match PyTorch's int64 index
/// convention without an extra cast pass.
///
/// `#[non_exhaustive]` — additional index dtypes (`u32` follows the
/// IndexOutputElement precedent) may land in future phases. Match
/// arms must include a `_ =>` catch-all.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IndexElementKind {
    /// Signed 32-bit index dtype — legacy default.
    I32,
    /// Signed 64-bit index dtype — PyTorch default.
    I64,
}

/// Sealed marker trait for the *output* index dtype produced by
/// arg-reduction kernels (`argmax` / `argmin` axis ops).
///
/// Phase 12.2 (Fuel team feedback): split out as a sibling of
/// [`IndexElement`] (which marks *input* index dtypes accepted by
/// indexing / embedding / segment kernels) so plans like
/// [`crate::ArgReduceKind`]-driven `ArgReducePlan` can dispatch over the
/// output dtype without affecting the input-index trait hierarchy.
///
/// Today's members are `u32`, `i32`, and `i64`. PyTorch defaults to
/// `i64`; CUB / NVIDIA libraries and some downstream frameworks (e.g.
/// Fuel) prefer `u32`. The trait is sealed because new members require
/// a matching FFI entry point in the `*-kernels-sys` crate.
pub trait IndexOutputElement:
    DeviceRepr + index_output_sealed::Sealed + Copy + Default + 'static
{
    /// Runtime tag for this output index element type.
    const KIND: IndexOutputKind;
}

impl index_output_sealed::Sealed for u32 {}
impl index_output_sealed::Sealed for i32 {}
impl index_output_sealed::Sealed for i64 {}

impl IndexOutputElement for u32 {
    const KIND: IndexOutputKind = IndexOutputKind::U32;
}
impl IndexOutputElement for i32 {
    const KIND: IndexOutputKind = IndexOutputKind::I32;
}
impl IndexOutputElement for i64 {
    const KIND: IndexOutputKind = IndexOutputKind::I64;
}

/// Runtime tag for an [`IndexOutputElement`]. `i64` is the default
/// (PyTorch convention) and the only variant prior to Phase 12.2;
/// `u32` and `i32` were added so downstream frameworks that prefer
/// narrower index dtypes (Fuel uses `u32`) can avoid a post-pass cast.
///
/// `#[non_exhaustive]` — additional output index dtypes (`u64` for
/// frameworks that prefer unsigned indices end-to-end) may land in
/// future phases. Match arms must include a `_ =>` catch-all.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum IndexOutputKind {
    /// Unsigned 32-bit output index dtype.
    U32,
    /// Signed 32-bit output index dtype.
    I32,
    /// Signed 64-bit output index dtype — PyTorch default.
    I64,
}

/// Strict-precision f32 element marker.
///
/// `#[repr(transparent)]` wrapper around `f32`. Identical memory layout
/// to a plain `f32` device buffer — a `DeviceBuffer<f32>` can be
/// reinterpreted as a `DeviceBuffer<F32Strict>` via `view_as` without
/// copying. The wrapper exists purely to drive kernel selection at the
/// Rust type level: choosing the `F32Strict` element routes the launch
/// through the SIMT (CUDA-cores) GEMM kernels, while the plain `f32`
/// element routes through the TF32 tensor-core kernels.
///
/// Numerical contract: full IEEE 754 binary32 multiply-add throughout
/// (no tensor-core warp-reduction nondeterminism).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, PartialOrd)]
pub struct F32Strict(pub f32);

// SAFETY: F32Strict is #[repr(transparent)] around f32, which is itself
// DeviceRepr. Same ABI, same Copy + 'static bounds.
unsafe impl DeviceRepr for F32Strict {}

impl Element for F32Strict {
    type Scalar = f32;
}

// ============================================================================
// KernelDtype umbrella impls — every concrete kernel dtype is sealed here.
// ============================================================================
//
// One macro keeps the 17 impls visually flat. The Phase 28 refactor
// removed `const KIND` from the per-family sibling traits (`Element`,
// `IntElement`, `FpElement`, `BinElement`); `KIND` now lives only on
// the [`KernelDtype`] supertrait, so `T::KIND` resolves uniquely
// under any subtrait bound.

macro_rules! impl_kerneldtype {
    ($($t:ty => $k:ident,)*) => {
        $(
            impl kerneldtype_sealed::Sealed for $t {}
            impl KernelDtype for $t {
                const KIND: ElementKind = ElementKind::$k;
            }
        )*
    };
}

impl_kerneldtype! {
    // Element family (FP + int + bool + complex)
    f16        => F16,
    bf16       => Bf16,
    f32        => F32,
    F32Strict  => F32Strict,
    f64        => F64,
    i32        => I32,
    i64        => I64,
    Bool       => Bool,
    Complex64  => Complex64,
    Complex128  => Complex128,
    // IntElement family (GEMM operand newtypes)
    S8         => I8,
    U8         => U8,
    S4         => I4,
    U4         => U4,
    S2         => I2,
    U2         => U2,
    // FpElement family (FP8)
    Fp8E4M3FN    => Fp8E4M3FN,
    Fp8E5M2    => Fp8E5M2,
    // BinElement family
    Bin        => B1,
}

/// Runtime tag for an [`Element`] or [`IntElement`].
///
/// Unified across the float and integer kernel families so that a single
/// kernel-SKU descriptor can describe any baracuda kernel.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElementKind {
    /// IEEE 754 binary16.
    F16,
    /// Brain-float 16.
    Bf16,
    /// IEEE 754 binary32 storage, multiplied at reduced mantissa precision
    /// where the target offers a faster reduced-precision path (on NVIDIA,
    /// TF32 tensor cores at 10-bit mantissa). Maps to the `f32` Rust type.
    F32,
    /// IEEE 754 binary32 storage, multiplied at full binary32 precision —
    /// the target's strict path, declining any reduced-precision
    /// substitution. Maps to the [`F32Strict`] wrapper type. Bit-stable on
    /// the same hardware.
    ///
    /// This is a **derivation input on the operand channel**, not a key
    /// dtype: `structure_key` folds it to [`ElementKind::F32`] and the
    /// strict-vs-reduced axis rides the contraction cell's math-precision
    /// coordinate (KISS-Classify §6.1-0005 forbids a strict-precision
    /// dtype token).
    F32Strict,
    /// IEEE 754 binary64. Maps to the [`prim@f64`] Rust type.
    F64,
    /// Signed 8-bit integer. Maps to the [`S8`] wrapper type. Routed
    /// through Ampere int8 tensor cores (`mma.sync m16n8k32` integer
    /// variant) with int32 accumulation; float `alpha` / `beta` let
    /// the kernel act as a dequantize-in-epilogue.
    I8,
    /// Signed 16-bit integer, two's-complement (KISS-Classify §6.1).
    ///
    /// Storage-only in this crate today: no wrapper type and no tensor-core
    /// path. It is in the vocabulary because §6.1-0001 pins the scalar dtype
    /// set at exactly twenty-four tokens and forbids omitting any of them — a
    /// party that cannot lower a dtype must still **name** it, so it can
    /// decline it as a known dtype rather than as an unknown token.
    I16,
    /// Unsigned 8-bit integer. Maps to the [`U8`] wrapper type. Same
    /// kernel family as [`S8`] with unsigned operands.
    U8,
    /// Unsigned 16-bit integer (KISS-Classify §6.1). Storage-only here, on the
    /// same terms as [`I16`](Self::I16).
    U16,
    /// Signed 32-bit integer. Maps to the `i32` Rust type via the
    /// [`Element`] impl. Two roles:
    /// 1. **Accumulator marker** for integer GEMM SKUs (reported by
    ///    [`crate::PrecisionGuarantee::accumulator`]).
    /// 2. **Input element** for elementwise integer arithmetic
    ///    (bitwise / comparison / scan ops). The same plan shapes used
    ///    for floating-point inputs extend to `i32` via the [`Element`]
    ///    impl.
    I32,
    /// Signed 64-bit integer. Maps to the `i64` Rust type via the
    /// [`Element`] impl. Used as an input element for the elementwise
    /// integer arithmetic family (bitwise / comparison / scan ops).
    /// PyTorch's default integer tensor dtype.
    I64,
    /// Boolean (1-byte storage). Maps to the [`Bool`] wrapper type via
    /// the [`Element`] impl. Used as the input element for the logical-
    /// op family (`logical_and` / `logical_or` / `logical_xor`) and as
    /// the output element for the comparison-op family
    /// (`eq` / `ne` / `gt` / `ge` / `lt` / `le`). Truthiness convention
    /// follows PyTorch: 0 = false, any non-zero byte = true.
    Bool,
    /// 8-bit floating-point, E4M3 encoding (1 sign + 4 exponent + 3
    /// mantissa, bias 7, max-finite 448, no infinities). Maps to the
    /// [`Fp8E4M3FN`] wrapper type. Routed through Ada / Hopper FP8 tensor
    /// cores (`mma.sync m16n8k32` FP8 variant) with F32 accumulation.
    Fp8E4M3FN,
    /// FP8 E4M3, AMD `fnuz` variant (bias 8, no −0, no infinities) —
    /// **RESERVED**, token `e4m3fnuz`.
    ///
    /// # Reserved means recognized, not usable
    ///
    /// KISS-Classify §6.1-0001 puts this in the closed set with **no
    /// computation semantics at this schema version**, and requires that a
    /// reader "MUST recognize it and distinguish it from an unknown token".
    /// Those are different obligations and the distinction is the whole point:
    /// an *unknown* token means the producer is speaking a vocabulary this
    /// reader does not have, while a *reserved* token means the vocabulary is
    /// shared and this member simply has no semantics yet. A consumer must be
    /// able to tell "you are newer than me" from "we agree, and this is
    /// parked".
    ///
    /// It is byte-incompatible with [`Fp8E4M3FN`](Self::Fp8E4M3FN) — same width,
    /// different bias and no infinities — so the two MUST NOT share a token
    /// and MUST NOT be substituted for one another.
    ///
    /// Every use in a `structure_key` dtype position is a **typed decline**.
    Fp8E4M3FNUZ,
    /// 8-bit floating-point, E5M2 encoding (1 sign + 5 exponent + 2
    /// mantissa, bias 15, IEEE-754-compatible inf / NaN). Maps to the
    /// [`Fp8E5M2`] wrapper type. Same FP8 tensor-core path as
    /// [`Fp8E4M3FN`] with the alternate operand tag
    /// (`.e5m2.e5m2.f32`).
    Fp8E5M2,
    /// MX shared block **scale**, E8M0 — 8-bit, all exponent, no mantissa, and
    /// **unsigned**: a scale carries no sign bit, so its width self-check is
    /// `exp + mantissa = 8 + 0`, not the signed-float `1 + e + m`.
    ///
    /// A scale is an ordinary §6.1 dtype because it is an ordinary 8-bit value.
    /// The MX *element* formats it scales ([`F4E2M1`](Self::F4E2M1),
    /// [`F6E2M3`](Self::F6E2M3), [`F6E3M2`](Self::F6E3M2)) ARE §6.1 rows since
    /// 0.29.0 (KISS-CLASSIFY §6.1-0014..0016, KISS#675 merged as-is per decision
    /// 301 A; the CireSnave/maintainer ruling of 2026-08-08 that kept them out of
    /// this enum is reversed, ROADMAP D5/U1b). They are usable as an operand,
    /// weight or output dtype, never as an accumulator (`ElementDtypeAsAccumulator`).
    F8E8M0,
    /// MX shared block **scale**, E6M2 — a finer-granularity sibling of
    /// [`F8E8M0`](Self::F8E8M0): +2 mantissa, −2 exponent, so less dynamic range.
    /// Also unsigned (`6 + 2 = 8`).
    ///
    /// **RESERVED since 0.14.0** (KISS-CLASSIFY §6.1-0013, KISS#517): recognized
    /// on parse, and a typed decline in any `structure_key` dtype position. OCP-MX
    /// v1.0 defines E8M0 as its only scale encoding, so no bit layout or
    /// computation semantics are pinned for E6M2. Unpopped never computed with it
    /// (the plan gate and every emitter already refused it); what changed is that
    /// a *token* naming it now declines instead of keying.
    F8E6M2,
    /// FP8 E5M2, AMD `fnuz` variant (bias 16, no −0, no infinities) —
    /// **RESERVED**, token `e5m2fnuz`. Same terms as
    /// [`Fp8E4M3FNUZ`](Self::Fp8E4M3FNUZ): recognized, distinguished from
    /// unknown, and declined.
    Fp8E5M2FNUZ,
    /// Signed 4-bit integer — packed-pair storage. Maps to the [`S4`]
    /// wrapper type. Routed through Ada Lovelace int4 tensor cores
    /// (`mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32`)
    /// with int32 accumulation; float `alpha` / `beta` let the kernel
    /// act as a dequantize-in-epilogue (same convention as the int8
    /// family).
    I4,
    /// Unsigned 4-bit integer — packed-pair storage. Maps to the [`U4`]
    /// wrapper type. Same kernel family as [`S4`] with the alternate
    /// operand tag (`.u4.u4.s32`).
    U4,
    /// 1-bit binary — packed-byte storage (8 bits per byte, LSB =
    /// lowest K index). Maps to the [`Bin`] wrapper type. Routed
    /// through Ampere+ binary tensor cores
    /// (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc`).
    /// Distinct programming model: the output is the raw popcount
    /// accumulator (s32), not a re-quantized b1.
    B1,
    /// Single-precision complex — interleaved real/imag pair of `f32`
    /// (`#[repr(C)]`). Maps to the [`Complex64`] wrapper type. Used by
    /// the FFT op family (Milestone 6.4) for spectrum-domain tensors.
    /// ABI-compatible with cuFFT's `cufftComplex`, NumPy's `complex64`,
    /// and PyTorch's `torch.complex64`.
    Complex64,
    /// Double-precision complex — interleaved real/imag pair of `f64`.
    /// Maps to the [`Complex128`] wrapper type. ABI-compatible with
    /// cuFFT's `cufftDoubleComplex`, NumPy's `complex128`, and
    /// PyTorch's `torch.complex128`.
    Complex128,
    /// Unsigned 32-bit integer — an **index / address dtype only**, NOT a
    /// compute dtype. Added for the Model-A gather/scatter contract wiring:
    /// Fuel keys the `indices` operand of `gather` / `index_select` /
    /// `scatter_add` / `index_add` as a FIXED U32 slot (`fuel-dispatch
    /// fkc/cpu_link.rs` — `[T, U32, T]` / `[T, U32, T, T]`), and the pre-existing
    /// enum had no `u32`. Device C type is `unsigned int` (4-byte index load);
    /// its FKC §5 spelling is `U32` (`fuel-dispatch fkc/lower.rs` `lower_dtype`).
    ///
    /// Deliberately NARROW: there is **no** `impl Element`/`KernelDtype` for the
    /// Rust `u32` type keyed to this tag (the index dtype rides the op's
    /// `ReadIndex`/`WriteIndex` role + the `entry_point` symbol, never a
    /// `T: Element` plan), and every COMPUTE-path match (arithmetic accumulation,
    /// reduction, vector/packed classification, `is_int_dtype`) REJECTS it. Only
    /// the index-load ctype, byte-size, and token/dtype codecs accept it. Adding
    /// this variant does NOT bump `STRUCTURE_KEY_VERSION` (no pre-existing cell
    /// uses u32, so every pre-existing token stays byte-identical — the codec
    /// is spelling-keyed, not discriminant-keyed).
    U32,
    /// Unsigned 64-bit integer (KISS-Classify §6.1). Storage-only here, on the
    /// same terms as [`I16`](Self::I16) — named so it can be declined as a
    /// known dtype rather than as an unknown token.
    U64,
    /// OCP MX v1.0 FP4 element, E2M1 (1 sign + 2 exponent + 1 mantissa, bias 1, no
    /// inf/NaN), token `f4e2m1` (KISS-CLASSIFY §6.1-0014). 4-bit storage: sub-byte,
    /// never vectorizes. Storage and key identity only here: the plan gate and
    /// every emitter decline it with a typed error until a codec lands.
    F4E2M1,
    /// OCP MX v1.0 FP6 element, E2M3 (1 + 2 + 3, bias 1, no inf/NaN), token
    /// `f6e2m3`. 6-bit storage, sub-byte. Same terms as [`F4E2M1`](Self::F4E2M1).
    F6E2M3,
    /// OCP MX v1.0 FP6 element, E3M2 (1 + 3 + 2, bias 3, no inf/NaN), token
    /// `f6e3m2`. 6-bit storage, sub-byte. Same terms as [`F4E2M1`](Self::F4E2M1).
    F6E3M2,
    /// IEEE-754 binary128 (1 + 15 + 112), token `f128` (KISS-CLASSIFY §6.1-0018, KISS 0.24.0, board 501 and 515). 128-bit
    /// storage. **Storage and key identity only here** (union batch 1, plan E1): the oracle and every emitter decline an
    /// operation on it by name until a software binary128 lands (plan E3).
    F128,
    /// Signed 128-bit two's-complement integer, token `i128` (§6.1-0017). Storage and key identity only until the wide
    /// oracle integer lands (plan E2); operations decline by name.
    I128,
    /// Unsigned 128-bit integer, token `u128` (§6.1-0017). Same terms as [`I128`](Self::I128).
    U128,
    /// Signed 256-bit two's-complement integer, token `i256` (§6.1-0017). Same terms as [`I128`](Self::I128).
    I256,
    /// Unsigned 256-bit integer, token `u256` (§6.1-0017). Same terms as [`I128`](Self::I128).
    U256,
    /// IEEE-style FP8 E3M4 (1 + 3 + 4, bias 3, with infinity and NaN), token `f8e3m4` (§6.1-0019; taken from LLVM
    /// `APFloat` `semFloat8E3M4` and `ml_dtypes`, which agree; Mojo's docstring reads it finite-only and KISS did not adopt
    /// that). Storage and key identity until the casts land (plan E1b).
    F8E3M4,
    /// Unsigned FP8 E4M3 **scale** (no sign bit, 4 + 3, bias 7, no infinity, NaN `0x7F`, range `[0, 448]`), token `f8ue4m3`
    /// (§6.1-0020; the NVFP4 block scale, sourced to NVIDIA/cutlass `5c179ede` `float8.h` and `exmy_base.h`). A scale type
    /// like [`F8E8M0`](Self::F8E8M0). Storage and key identity until the casts land (plan E1b).
    F8UE4M3,
    /// FP8 E4M3 with exponent **bias 15** (Triton `float8e4b15`), token `f8e4m3b15` — **RESERVED**
    /// (KISS-CLASSIFY §6.1-0021). Same terms as [`Fp8E4M3FNUZ`](Self::Fp8E4M3FNUZ): recognized, distinguished from
    /// unknown, and a typed decline in any `structure_key` dtype position. Byte-incompatible with
    /// [`Fp8E4M3FN`](Self::Fp8E4M3FN) (bias 15, not 7), so the two never share a token or substitute for each other.
    Fp8E4M3B15,
    /// Unsigned FP8 E5M3 **scale** (no sign bit, 5 + 3, bias 15, no infinity, NaN `0xFF`, range `[0, 114688]`), token
    /// `f8ue5m3` (KISS-CLASSIFY §6.1-0022, KISS 0.35.0; `float_ue5m3_t` in NVIDIA/cutlass `float8.h`, and the bias has that
    /// one source). A scale type like [`F8UE4M3`](Self::F8UE4M3): a stored element read and written through a `Cast`.
    F8UE5M3,
    /// `i2` (KISS-CLASSIFY-6.1-0023): signed 2-bit, two's complement in `[-2, 1]`, four per byte with element 0 in the two
    /// least-significant bits. Maps to the [`S2`] wrapper type. No matrix operation takes it.
    I2,
    /// `u2` (§6.1-0023): unsigned 2-bit in `[0, 3]`, packed as [`I2`](Self::I2). Maps to the [`U2`] wrapper type.
    U2,
    /// `s1z4m11` (KISS-CLASSIFY-6.1-0024): a 16-bit signed integer whose values lie in `[-2047, 2047]`. The source states the
    /// range and the 16-bit width and no bit packing, so the element is defined by its value range; this crate's oracle
    /// stores it as a 16-bit two's-complement word, which is a storage choice and not a statement about any device. It is
    /// the input type of the `.kind::ti16` form of `Stmt::Tcgen05Mma`; its accumulator is `I32`.
    S1Z4M11,
}

impl ElementKind {
    /// Every variant, in declaration order.
    ///
    /// `ElementKind` is a **closed** set — KISS-Classify §6.1-0001 pins the
    /// vocabulary and forbids omitting a member — so being able to enumerate it
    /// is part of what the type is for. Conformance checking in particular needs
    /// it: comparing this crate's dtype vocabulary against KISS's manifest means
    /// enumerating both sides, and a comparison that can only walk one of them
    /// checks half the property (a *missing* token and an *extra* one are
    /// different bugs).
    ///
    /// # This is 40 entries against a 39-token vocabulary
    ///
    /// Not a discrepancy. [`F32Strict`](Self::F32Strict) is a derivation input
    /// on the operand channel, not a key dtype: it folds to
    /// [`F32`](Self::F32) and spells the same `f32` token (sk3 D4 retired
    /// `f32s`; §6.1-0005 forbids a strict-precision dtype token). So 40 variants
    /// produce 39 distinct tokens, and **the token image is the thing to compare
    /// across implementations** — comparing variant counts manufactures
    /// divergence that isn't on the wire.
    ///
    /// # Keeping it complete
    ///
    /// Adding a variant here is already a deliberate workspace-wide event: the
    /// enum is intentionally exhaustive, so a new variant breaks the build at
    /// every match site including the token codec. If a new variant carries a
    /// §6.1 token but is missed here, `tests/kiss_dtype_manifest.rs` fails — the
    /// vendored manifest would list a token this list cannot produce.
    pub const ALL: [Self; 40] = [
        Self::F16,
        Self::Bf16,
        Self::F32,
        Self::F32Strict,
        Self::F64,
        Self::I8,
        Self::I16,
        Self::U8,
        Self::U16,
        Self::I32,
        Self::I64,
        Self::Bool,
        Self::Fp8E4M3FN,
        Self::Fp8E4M3FNUZ,
        Self::Fp8E5M2,
        Self::F8E8M0,
        Self::F8E6M2,
        Self::Fp8E5M2FNUZ,
        Self::I4,
        Self::U4,
        Self::B1,
        Self::Complex64,
        Self::Complex128,
        Self::U32,
        Self::U64,
        Self::F4E2M1,
        Self::F6E2M3,
        Self::F6E3M2,
        Self::F128,
        Self::I128,
        Self::U128,
        Self::I256,
        Self::U256,
        Self::F8E3M4,
        Self::F8UE4M3,
        Self::Fp8E4M3B15,
        Self::F8UE5M3,
        Self::I2,
        Self::U2,
        Self::S1Z4M11,
    ];

    /// Whether this dtype is **reserved** by KISS-Classify §6.1-0001: part of
    /// the closed vocabulary, with **no computation semantics** at this schema
    /// version.
    ///
    /// A reserved dtype is recognized on parse and MUST be distinguishable from
    /// an unknown token — those mean different things. *Unknown* says the peer
    /// is speaking a vocabulary this reader does not have; *reserved* says the
    /// vocabulary is shared and this member is parked. A consumer needs to tell
    /// "you are newer than me" from "we agree, and this is not usable yet",
    /// because only the first is a version problem.
    ///
    /// Using one in any dtype position of a `structure_key` is a typed decline
    /// (§6.7-0009), distinct from the unknown-token decline. Activating a
    /// reserved spelling is a future additive schema event.
    #[must_use]
    pub const fn is_reserved(self) -> bool {
        matches!(
            self,
            Self::Fp8E4M3FNUZ | Self::Fp8E5M2FNUZ | Self::F8E6M2 | Self::Fp8E4M3B15
        )
    }

    /// Whether this is an OCP MX **element** format (`f4e2m1`, `f6e2m3`,
    /// `f6e3m2`; KISS-CLASSIFY §6.1-0014). Usable as an operand, weight or output
    /// dtype, but never as an accumulator (§6.1-0016): a position that names one
    /// as `<acc>` typed-declines with `ElementDtypeAsAccumulator`.
    #[must_use]
    pub const fn is_mx_element(self) -> bool {
        matches!(self, Self::F4E2M1 | Self::F6E2M3 | Self::F6E3M2)
    }
}

/// Math precision used by the FMA / tensor-core instruction.
///
/// Distinct from the *input* element type because tensor cores can take
/// inputs at one precision and reduce through an instruction at a
/// different precision (most notably TF32: F32 inputs, 10-bit-mantissa
/// math).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MathPrecision {
    /// IEEE 754 binary16 multiply-add.
    F16,
    /// Brain-float 16 multiply-add.
    Bf16,
    /// TensorFloat-32 (10-bit mantissa) multiply-add. Inputs are stored
    /// as F32 but reduced through TF32 tensor cores.
    Tf32,
    /// IEEE 754 binary32 multiply-add (CUDA cores, no tensor cores).
    F32,
    /// IEEE 754 binary64 multiply-add via Ampere FP64 tensor cores
    /// (DGEMM).
    F64,
    /// 8-bit integer multiply-add (`mma.sync m16n8k32` integer variant)
    /// with int32 accumulation. Used by both signed (s8) and unsigned
    /// (u8) integer GEMM SKUs; the multiply operands are 8-bit, the
    /// accumulator is 32-bit, and the multiply-add uses the
    /// `OpMultiplyAddSaturate` operator (clamps the accumulator on
    /// overflow rather than wrapping).
    Int8,
    /// FP8 E4M3 multiply-add (`mma.sync m16n8k32` FP8 variant) with F32
    /// accumulation. Inputs are E4M3 (8-bit), the accumulator is F32,
    /// and the epilogue cast saturates to the E4M3 max-finite (±448).
    Fp8E4M3FN,
    /// FP8 E5M2 multiply-add. Same instruction family as
    /// [`Fp8E4M3FN`](Self::Fp8E4M3FN) but with the E5M2 encoding (wider
    /// exponent, narrower mantissa).
    Fp8E5M2,
    /// 4-bit integer multiply-add (`mma.sync m16n8k64` int4 variant)
    /// with int32 accumulation. Used by both signed (s4) and unsigned
    /// (u4) integer GEMM SKUs; the multiply operands are 4-bit
    /// (packed-pair storage in memory), the accumulator is 32-bit, and
    /// the multiply-add uses the `satfinite` operator (clamps the
    /// accumulator on overflow rather than wrapping). sm_89+.
    Int4,
    /// 1-bit binary `xor.popc` multiply-add
    /// (`mma.sync m16n8k256` b1 variant) with int32 accumulation. The
    /// "multiply" is per-bit XOR and the "add" is popcount. Used by
    /// the binary GEMM SKU; operands are 1-bit (packed 8-per-byte in
    /// memory), the accumulator is 32-bit, and the output is the
    /// **raw** popcount accumulator — no re-quantization back to b1.
    /// sm_80+.
    Binary,
}
