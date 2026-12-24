// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable-C CPU lowering — the second backend (v1), proving the neutral
//! [`unpopped::plan::KernelPlan`] IR is genuinely backend-agnostic.
//!
//! [`CpuC`] emits **portable C99** (compiles + runs GPU-free) for the scalar
//! contiguous Elementwise path — a plain `void` function over a serial
//! `for (long long i = 0; i < n; ++i)` loop, `#include <math.h>` for the transcendental
//! atoms, and NONE of CUDA's `extern "C" __global__` / `blockIdx` / `threadIdx`
//! launch harness. It is a third independent leg of the correctness triangle
//! (CUDA emitter ↔ CPU-C emitter ↔ Rust oracle).
//!
//! ## What is reused vs. new (per `baracuda:docs/backend-agnostic-emission-design.md`)
//!
//! The expression seam is already the correct factoring: the body math lowers
//! through the SAME language-neutral [`lower_dag`] the CUDA scalar path uses,
//! against a CpuC [`Lowering`]. The per-op spellers CUDA injects are ~95%
//! portable C99 (`powf`/`fmaxf`/`fmodf`/`atan2f`/the `Cmp*` operators/the ternary
//! select), so this backend REUSES them verbatim — [`unpopped::cfamily::binary_f32`] /
//! [`unpopped::cfamily::binary_f64`] / [`unpopped::cfamily::binary_int`] /
//! [`unpopped::cfamily::select_f32`] / [`unpopped::cfamily::select_f64`], plus
//! [`unpopped::backend::const_lit`] (`INFINITY`/decimal — already valid C, and
//! `<math.h>` supplies the macro; a NaN is spelled by bit pattern, see `nan`). The ONLY CUDA-specific unary atom is
//! `rsqrt`; the CpuC unary twin (`unary_f32_cpu`/`unary_f64_cpu`) now delegates
//! wholly to [`unpopped::cfamily::unary_f32`] / [`unpopped::cfamily::unary_f64`].
//! It used to override `Rsqrt` because the shared default spelled the CUDA
//! intrinsic `rsqrtf(x)`; that default is now portable C99
//! (`(1.0f/sqrtf(x))`), so the override is deleted rather than left redundant.
//! Because the reused CUDA fns are promoted
//! `pub(crate)` with their bodies untouched, every CUDA golden stays
//! byte-identical.
//!
//! ## v1 scope (honest boundary)
//!
//! - Dtypes: see [`Backend::supports_dtype`] for the exact allowlist. The
//!   narrow floats (FP8, and `F16`/`Bf16` since 0.15.0) are stored in an integer
//!   carrier and computed at `float` through a codec emitted with the kernel.
//! - Schedules: only [`Schedule::Scalar`] (the scalar contiguous Elementwise
//!   path). Every other schedule (Vectorized/Strided/Reduction/…) is a typed
//!   [`LowerError::UnsupportedSchedule`] decline. Kernel-layer kernels take the
//!   separate [`Backend::lower_kernel`] path (serial C, `kernel.rs`). Because the scalar
//!   schedule is only ever chosen for a contiguous, single-output, view/gather/
//!   scatter/offset/coord-free Elementwise cell, accepting only it inherently
//!   excludes every complex case.

use unpopped::backend::{
    Backend, Decline, DeclinedOp, DtypeSupport, GeneratedKernel, LowerError, Lowering, Spelling,
    lower_dag, lower_dag_all,
};
use unpopped::cfamily::{
    SpellError, assert_no_int_div_or_const, binary_f32, binary_f64, binary_int, complex_arith,
    complex_helpers, dtype_tag, fp8_helpers, half_helpers, narrow_load_fn, out_ctype_of,
    param_args, param_ctype, promote_load_f32, scalar_ctype, select_f32, select_f64, store_expr_of,
    sub_byte_helpers, sub_byte_load_fn, sub_byte_store_fn, unary_f32, unary_f64,
};
use unpopped::ir::{BinaryOp, ExprDag, UnaryOp, is_bit_or_sign_move};
use unpopped::plan::{KernelPlan, Schedule};
use unpopped_vocab::{ElementKind, TargetId};

mod base;
mod collective;
mod collective_tuple;
mod dyn_layout;
mod dynamic;
mod kernel;
mod launch;
mod matrix;
mod mma;
mod module;
mod nan;
mod narrow;
mod packed;
mod pointer;
pub use module::lower_module;
pub use struct_abi::StructAbi;
mod double_math;
mod qualified;
mod struct_abi;
mod typed;

/// The portable-C CPU backend. Lowers a [`KernelPlan`] to `.c` source.
#[derive(Copy, Clone, Debug, Default)]
pub struct CpuC;

impl CpuC {
    /// `lower_kernel`, with each struct-typed parameter passed as `abi` says (ROADMAP U23). `Flattened` is `lower_kernel`;
    /// `ByValue` and `ByAddress` export one C `struct` argument per struct parameter, and the kernel body is unchanged.
    ///
    /// # Errors
    ///
    /// As [`Backend::lower_kernel`]; also a struct parameter in a launch of several devices.
    pub fn lower_kernel_with(
        &self,
        kernel: &unpopped::kernel::KernelFn,
        abi: StructAbi,
    ) -> Result<GeneratedKernel, LowerError> {
        struct_abi::lower_kernel_abi(kernel, abi)
    }
}

impl Backend for CpuC {
    fn name(&self) -> &str {
        "cpu_c"
    }
    fn provider(&self) -> &str {
        // The in-tree portable-C reference backend is provided by the generator
        // itself, not by any vendor — so it reports the generator's name.
        "unpopped"
    }

    fn supports_dtype(&self, dtype: ElementKind, _target: TargetId) -> DtypeSupport {
        // # An ALLOWLIST of what this backend can COMPUTE — not a storage check
        //
        // This used to be `!matches!(F16 | Bf16) && scalar_ctype(dtype).is_some()`:
        // "has a C type spelling, minus two". That reads as a compute question
        // and is a **storage** question. `scalar_ctype` returns the CARRIER —
        // `unsigned char` for FP8, bool and the sub-byte dtypes, `unsigned short`
        // for the halves (`__half` until 0.15.0). Those spell how a value is
        // *stored*, not whether this emitter can do arithmetic on it.
        //
        // It happened to be correct, for a reason the predicate never stated:
        // CpuC also emits software codecs (`fp8_helpers`, `sub_byte_helpers`,
        // `complex_helpers`), so the carrier plus a codec really is compute
        // support here. And the `F16`/`Bf16` exclusion was the patch over the
        // gap — proof the inference had already broken once and been special-
        // cased rather than fixed.
        //
        // The live hazard was a denylist over a growing set: give any new dtype
        // a `scalar_ctype` spelling and CpuC would silently claim it computes,
        // with nobody having written the codec. **Storage support and compute
        // support are two distinct facts and one must never imply the other** —
        // Vulkane's `st16` finding (`storageBuffer16BitAccess` is storage; a
        // device may hold 16-bit data and do the math in f32), and Baracuda's
        // CUDA mirror (fp8 lives in memory anywhere but computes only on Ada+;
        // bf16 loads broadly while tensor-core math is arch-gated).
        //
        // So: an exhaustive match naming what this emitter actually computes.
        // `ElementKind` is deliberately not `#[non_exhaustive]`, so a new dtype
        // is a build error HERE and someone has to say whether CpuC computes it.
        //
        // `_target` is unused, and that is this backend's honest answer rather
        // than a stub. CpuC emits portable C99: what it can spell is a property
        // of the C standard, not of the machine the result runs on. A backend
        // with vendor intrinsics is where the parameter earns its keep.
        match dtype {
            // Native C scalar arithmetic.
            ElementKind::F32
            | ElementKind::F32Strict
            | ElementKind::F64
            | ElementKind::I8
            | ElementKind::U8
            | ElementKind::I16
            | ElementKind::U16
            | ElementKind::I32
            | ElementKind::U32
            | ElementKind::I64
            | ElementKind::U64
            | ElementKind::Bool => DtypeSupport::Supported,
            // Carrier + an emitted software codec, which is what makes the
            // storage type sufficient for these. The halves joined in 0.15.0,
            // when `cfamily::half_helpers` gave them one.
            ElementKind::Fp8E4M3FN
            | ElementKind::Fp8E5M2
            | ElementKind::F16
            | ElementKind::Bf16
            | ElementKind::I4
            | ElementKind::U4
            | ElementKind::I2
            | ElementKind::U2
            | ElementKind::B1
            | ElementKind::Complex64
            | ElementKind::Complex128 => DtypeSupport::Supported,
            // Declined BY DESIGN: the MX shared block scales are sibling
            // operands (§6.1-0013), never an element compute dtype; and the
            // reserved `fnuz` pair must never lower at this schema version.
            ElementKind::F8E8M0
            | ElementKind::F8E6M2
            | ElementKind::Fp8E4M3FNUZ
            | ElementKind::Fp8E5M2FNUZ
            | ElementKind::Fp8E4M3B15
            | ElementKind::S1Z4M11 => DtypeSupport::Unsupported,
            // Declined until a codec lands: the OCP MX element formats (§6.1-0014)
            // are storage and key identity only. Sub-byte storage with no emitted
            // carrier or decode, so "not computed" is the honest answer.
            ElementKind::F4E2M1 | ElementKind::F6E2M3 | ElementKind::F6E3M2 => {
                DtypeSupport::Unsupported
            }
            // Declined by name (union batch 1, KISS 0.24.0, §6.1-0017 to -0020): storage and key identity only. The 128 and
            // 256-bit integers need a wide oracle integer (plan E2), `F128` a software binary128 (plan E3), and the two
            // 8-bit formats a codec (plan E1b); C99 spells none of them.
            ElementKind::F128
            | ElementKind::I128
            | ElementKind::U128
            | ElementKind::I256
            | ElementKind::U256
            | ElementKind::F8E3M4
            | ElementKind::F8UE4M3
            | ElementKind::F8UE5M3 => DtypeSupport::Unsupported,
        }
    }

    fn lower_kernel(
        &self,
        kernel: &unpopped::kernel::KernelFn,
    ) -> Result<GeneratedKernel, LowerError> {
        kernel::lower_kernel(kernel)
    }

    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        // Dtype guard. This is now the ONE place the cpu_c legality surface is
        // stated — the JIT no longer keeps its own copy (it used to pre-check
        // against a CUDA-derived table applied to every backend).
        if !self
            .supports_dtype(plan.dtype, plan.key.target)
            .is_supported()
        {
            return Err(LowerError::UnsupportedDtype {
                dtype: plan.dtype,
                detail: "cpu_c backend v1: not in this backend's compute allowlist \
                         (see `CpuC::supports_dtype`)"
                    .to_string(),
            });
        }
        let ctype =
            scalar_ctype(plan.dtype).expect("supports_dtype gate guarantees a scalar ctype");
        // v1 mirrors the single-store `emit_scalar`. A MULTI-output elementwise op
        // can also key `Schedule::Scalar` (the CUDA `emit_scalar_multi` path); the
        // N-store CPU emitter is a follow-up, so reject it honestly here.
        if plan.n_outputs != 1 {
            return Err(LowerError::UnsupportedPlanShape {
                detail: format!(
                    "cpu_c backend v1: single-output only (the N-store multi-output emitter \
                     is a follow-up); op '{}' has {} outputs",
                    plan.op_name, plan.n_outputs
                ),
            });
        }
        // Independent int Div/Const backstop, REUSED from the CUDA emitter (same
        // dtype-blind hazard: a `Const` is spelled as an f64 literal, infix `Div`
        // is `/` — both device/host dangerous at an integer dtype). The plan gate
        // (`check_int_op_admissibility`) rejects these upstream; this is the
        // gate-every-layer backstop, identical coverage to `Cuda::lower`.
        if unpopped::plan::is_int_dtype(plan.dtype) {
            // v1 is Elementwise/Scalar-only (panics below on any other
            // schedule), so the reduction-predicate exemption never applies
            // here — always `false` for both flags (inert; `in_reduction`
            // false already excludes the exemption regardless of
            // `at_reduction_root`), same coverage as before Task 3b.
            assert_no_int_div_or_const(plan.body, plan.dtype, false, false);
        }
        match plan.schedule {
            Schedule::Scalar => emit_scalar_cpu(plan, ctype),
            other => Err(LowerError::UnsupportedSchedule {
                detail: format!(
                    "cpu_c backend v1: Elementwise (the scalar contiguous path) ONLY — got \
                     schedule {other:?}. Vectorized / Strided / Reduction / RowReduce / \
                     Contraction / Scan / Window / RowSort / Im2Col are follow-ups; the \
                     scalar schedule is chosen precisely for the contiguous, single-output, \
                     non-strided Elementwise cell this v1 serves."
                ),
            }),
        }
    }
}

/// The scalar contiguous Elementwise emitter — the CPU twin of
/// `baracuda_cuda_emit::cuda`'s `emit_scalar`. Same body math ([`lower_dag`] over the shared
/// seam), but a plain `void` signature + `#include <math.h>` + a SERIAL
/// `for (long long i = 0; i < n; ++i)` loop instead of the `extern "C" __global__`
/// header and the grid-stride prologue.
fn emit_scalar_cpu(plan: &KernelPlan<'_>, ctype: &str) -> Result<GeneratedKernel, LowerError> {
    let name = format!("unpopped_cpu_{}_{}", plan.op_name, dtype_tag(plan.dtype));
    let n = plan.n_inputs;
    let octype = out_ctype_of(plan, 0, ctype);
    let mut s = String::new();
    s.push_str("// Generated by unpopped (cpu_c backend) — do not edit.\n");
    s.push_str(&format!(
        "// op: {} | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    // Portable C99: `<math.h>` supplies the transcendental atoms (expf/sqrtf/…),
    // the `Cmp`/`Rem` helpers, and the `INFINITY` macro `const_lit` emits.
    s.push_str("#include <math.h>\n\n");
    // Cast/Bitcast saturate through helpers that travel with the kernel. Emitted only
    // for a typed body, so every untyped kernel is byte-identical to before.
    if unpopped::types::is_typed(plan.body) {
        s.push_str(typed::TYPED_HELPERS);
        s.push('\n');
    }
    // A flush-to-zero qualifier needs its helper in the kernel; only then.
    if body_uses_ftz(plan.body) {
        s.push_str(qualified::FTZ_HELPER);
        s.push('\n');
    }
    // A NARROW FLOAT cell stores an integer carrier and computes at f32, so its
    // codec has to travel with the kernel. EMITTED rather than intrinsic-named,
    // which is what keeps this backend portable C.
    if let Some(helpers) = fp8_helpers(plan.dtype).or_else(|| half_helpers(plan.dtype)) {
        s.push_str(helpers);
        s.push('\n');
    }
    // A SUB-BYTE cell's elements share a byte, so its pack/unpack travels with
    // the kernel too. See `sub_byte_helpers` for why the store is safe HERE and
    // must not be copied into a threaded backend: it is a read-modify-write and
    // this backend's loop is serial.
    if let Some(helpers) = sub_byte_helpers(plan.dtype) {
        s.push_str(helpers);
        s.push('\n');
    }
    // A COMPLEX cell's type is a struct this kernel defines, and its arithmetic
    // is calls rather than operators — see `complex_helpers` for why C99
    // `_Complex` is not an option on a module that claims to be neutral.
    if let Some(helpers) = complex_helpers(plan.dtype) {
        s.push_str(helpers);
        s.push('\n');
    }
    s.push_str(&format!("void {name}(\n"));
    for i in 0..n {
        s.push_str(&format!("    const {ctype}* in{i},\n"));
    }
    s.push_str(&format!("    {octype}* out,\n"));
    s.push_str(&format!(
        "    long long n{})\n{{\n",
        param_args(plan.body, param_ctype(plan))
    ));
    // For a narrow float the LEAF promotes and the BODY is float-typed; for
    // everything else the leaf is the raw element and the body is the storage
    // type. `promote_load_f32` returns its argument unchanged for dtypes that
    // need no detour, so the two cases share one expression.
    let narrow = narrow_load_fn(plan.dtype).is_some();
    // A sub-byte element is not addressable, so its leaf is a helper CALL that
    // unpacks it, and the body computes at `int` — the width C promotes a nibble
    // or a bit to anyway.
    let packed = sub_byte_load_fn(plan.dtype);
    // ⚠️ KISS-OPS-6.16-0009: an op whose §6.13 decomposition contains no
    // arithmetic COMPUTES NOTHING, so there is nothing to round — its result is
    // the moved operand, bits exact, payload and sign included.
    //
    // A narrow float normally lowers promote -> compute in f32 -> round back.
    // For a body that only MOVES (`max_prop`/`min_prop`/`select` over inputs)
    // that round-trip is non-conforming, and measurably so: the E5M2 store codec
    // is `if (x != x) return 0x7F`, which collapses every NaN encoding —
    // `0x7D`, `0x7E`, `0x7F` and the negatives — onto one constant. A moved
    // signalling NaN is quieted AND a moved quiet NaN loses its payload.
    //
    // So a pure-move body promotes ONLY to run the comparison and selects the
    // RAW storage value, exactly as baracuda's `cuda_select` already does.
    //
    // ⚠️ NOT a global removal of the round-trip. `max(a, b) + c` must keep it —
    // KISS-OPS-6.16-0010 requires arithmetic to quiet a signalling NaN, so
    // stripping it everywhere would satisfy 0009 and BREAK 0010. The
    // decomposition decides, per body, which is what `is_bit_move` computes.
    // `is_bit_or_sign_move`, not `is_bit_move`: `neg`/`abs`/`copysign` alter one
    // bit and compute nothing, so they have no rounding step for a store codec to
    // apply either. The narrower predicate shipped first and left exactly those
    // three on the arithmetic path — see the sign-edit arm of `cpu_unary_bit_move`.
    let bit_move = narrow && is_bit_or_sign_move(plan.body);
    let body_ctype = if bit_move {
        ctype
    } else if narrow {
        "float"
    } else if packed.is_some() {
        "int"
    } else {
        ctype
    };
    let acc = |idx: u8| {
        Ok(Spelling::Spelled(match packed {
            // A bit-move leaf is the STORAGE element itself, undecoded.
            _ if bit_move => format!("in{idx}[i]"),
            Some(f) => format!("{f}(in{idx}, i)"),
            None => promote_load_f32(plan.dtype, &format!("in{idx}[i]")),
        }))
    };
    // ⚠️ A bit-move spelling names each operand FIVE times
    // (`pa != pa ? a : (pb != pb ? b : (pa >= pb ? a : b))`), so inlining
    // duplicates whole subexpressions per reference — 5^depth for nested moves,
    // and `max(max(a,b),c)` already emits the inner max six times. That is
    // exactly the hazard `lower_dag_all` documents and exists for: hoisting every
    // non-leaf makes each reference a NAME rather than an expression, so the text
    // stays linear. Values are unchanged either way.
    //
    // The non-move narrow path has the same property and always has
    // (`binary_f32`'s Max names each operand four times); it is left alone here
    // rather than widened into, but it is the same latent shape.
    let dag = ExprDag::from_expr(plan.body);
    // Built through the BUILDER, not a struct literal. `Lowering` is
    // `#[non_exhaustive]`, so this is the only route available to a backend
    // outside the `unpopped` crate — which this one now is. Writing the literal
    // was possible only while the emitter lived in core, and doing so is what hid
    // a missing `.arith()` setter: the seam existed on the struct and was
    // unreachable through the builder every out-of-crate backend has to use.
    //
    // `reduced` and `coord` are omitted deliberately. Their builder defaults
    // panic with a message naming the missing seam and what to do about it, which
    // is strictly better than the hand-written panics that used to sit here — and
    // omitting them means the defaults are exercised rather than shadowed by
    // every emitter passing its own copy.
    let un = |op, x: String| {
        if bit_move {
            cpu_unary_bit_move(op, &x, plan.dtype)
        } else {
            cpu_unary(op, x, plan.dtype)
        }
    };
    let bin = |op, a: String, b: String| {
        if bit_move {
            cpu_binary_bit_move(op, &a, &b, plan.dtype)
        } else {
            cpu_binary(op, a, b, plan.dtype)
        }
    };
    // Complex compute types are structs, so their arithmetic is a call. Every
    // other dtype falls through to the C operator.
    let ar = |op: unpopped::ir::ArithOp, a: String, b: String| {
        Ok(Spelling::Spelled(
            complex_arith(plan.dtype, op, &a, &b)
                .unwrap_or_else(|| format!("({a} {} {b})", op.c_operator())),
        ))
    };
    let sel = |c, a, b| cpu_select(c, a, b, plan.dtype);
    let fm = |a, b, c| cpu_fma(a, b, c, plan.dtype);
    let cs = |x: String, from, spec| typed::cpu_cast(x, from, spec);
    let bc = |x: String, from, to| typed::cpu_bitcast(x, from, to);
    let tn = |t| typed::c_type(t).map(str::to_string);
    let ql = |op, operands, n| qualified::cpu_qualified(op, operands, n, plan.dtype);
    let cst = |v| Ok(nan::spell(v, plan.dtype == ElementKind::F32));
    let ci = |v, t| typed::cpu_const_int(v, t);
    let io = |op, t, operands: Vec<String>| typed::cpu_int_op(op, t, &operands, plan.dtype);
    let lowering = Lowering::builder(&acc, &un, &bin)
        .arith(&ar)
        .select(&sel)
        .fma(&fm)
        .cast(&cs)
        .bitcast(&bc)
        .qualified(&ql)
        .compute_dtype(plan.dtype)
        .type_name(&tn)
        .constant(&cst)
        .const_int(&ci)
        .int_op(&io)
        .build();
    let (prelude, root) = if bit_move {
        lower_dag_all(&dag, body_ctype, &lowering)?
    } else {
        lower_dag(&dag, body_ctype, &lowering)?
    };
    // A bit-move root is ALREADY the storage type — re-encoding it is exactly the
    // step 6.16-0009 forbids. Only the same-dtype case is bypassed; a genuine
    // dtype change still converts, because that IS a computation.
    let store = if bit_move && plan.out_dtype_of(0) == plan.dtype {
        root
    } else {
        store_expr_of(plan, 0, root)
    };
    // A packed store is a STATEMENT, not an assignment: several elements share a
    // byte, so there is no per-element lvalue to assign to. Writing `out[i] = ..`
    // for a sub-byte dtype silently treats the packed buffer as one byte per
    // element — it compiles, it runs, and it scrambles every lane past the first.
    // Everything else keeps the plain form byte-identically.
    let store_line = |indent: &str| match sub_byte_store_fn(plan.dtype) {
        Some(f) => format!("{indent}{f}(out, i, {store});\n"),
        None => format!("{indent}out[i] = {store};\n"),
    };
    if prelude.is_empty() {
        s.push_str("    for (long long i = 0; i < n; ++i)");
        s.push_str(&store_line(" "));
    } else {
        // Shared interiors: hoist the `tmp` block inside the loop (its RHS reads
        // the per-`i` inputs), so a shared value is computed once per element —
        // the same placement as the CUDA scalar path.
        s.push_str("    for (long long i = 0; i < n; ++i) {\n");
        for decl in &prelude {
            s.push_str(&format!("        {decl}\n"));
        }
        s.push_str(&store_line("        "));
        s.push_str("    }\n");
    }
    s.push_str("}\n");
    Ok(GeneratedKernel::new(name, s))
}

/// Lower a unary op for `dtype` on the CPU — the twin of `baracuda_cuda_emit::cuda`'s
/// `cuda_unary`. A narrow float was decoded to `float` at the leaf, so f32/f64 route
/// to the CpuC unary spellers ([`unary_f32_cpu`]/[`unary_f64_cpu`]); an integer
/// dtype has no unary math (the ir admissibility table rejects it), so the panic
/// is the emitter backstop.
fn cpu_unary(op: UnaryOp, x: String, dtype: ElementKind) -> Result<Spelling, LowerError> {
    // an integer bit operation (Popc, Clz, Brev) is a kernel-layer, integer-only operation the oracle defines; cpu_c does not
    // spell it yet, so it declines by name rather than reaching a float speller
    if op.is_bit_op() {
        return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Unary(op),
            dtype,
            why: "an integer bit operation is not lowered by cpu_c v1".to_string(),
        }));
    }
    let spelled = match dtype {
        // Promoted to `float` at the leaf, so unary math is f32 math.
        ElementKind::F32
        | ElementKind::F32Strict
        | ElementKind::Fp8E4M3FN
        | ElementKind::Fp8E5M2
        | ElementKind::F16
        | ElementKind::Bf16 => unary_f32_cpu(op, x),
        ElementKind::F64 => unary_f64_cpu(op, x),
        _ => {
            return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Unary(op),
                dtype,
                why: "no lowering at this dtype in cpu_c v1".to_string(),
            }));
        }
    };
    match spelled {
        Ok(text) => Ok(Spelling::Spelled(text)),
        // the speller's typed refusal (B1) becomes a named decline, never a panic
        Err(e) => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Unary(op),
            dtype,
            why: e.to_string(),
        })),
    }
}

/// The f32 unary twin: now a straight delegation to
/// [`unpopped::cfamily::unary_f32`], every arm of which is a C99 `<math.h>`
/// function.
///
/// It used to override `Rsqrt`, because the shared default spelled the CUDA
/// intrinsic `rsqrtf(x)` — not portable C. That default is fixed, so the
/// override is gone rather than left redundant, and **the deletion is the
/// point**: while it stood, CpuC never exercised the neutral default, so the
/// only in-tree backend that could have caught a non-portable default was the
/// one opted out of it. A duplicate is not a guard.
fn unary_f32_cpu(op: UnaryOp, x: String) -> Result<String, SpellError> {
    unary_f32(op, x)
}

/// The f64 unary twin — a straight delegation, for the reason given on
/// [`unary_f32_cpu`].
fn unary_f64_cpu(op: UnaryOp, x: String) -> Result<String, SpellError> {
    unary_f64(op, x)
}

/// The by-name decline of a binary op the c-family speller refused (an integer-only operation on a float, or a CUDA/POSIX-only
/// libm member with no portable C99 spelling): never a panic, never a fallback spelling.
fn declined_binary(op: BinaryOp, dtype: ElementKind, e: &SpellError) -> Spelling {
    Spelling::Declined(Decline::UnsupportedDtypeForOp {
        op: DeclinedOp::Binary(op),
        dtype,
        why: e.to_string(),
    })
}

/// Lower a non-infix binary op for `dtype` on the CPU — REUSES the CUDA spellers
/// verbatim (`powf`/`atan2f`/`copysignf`/`fmaxf`/`fmodf`/the `Cmp*` operators are
/// all C99, and the int-op speller is raw C operators). Mirrors the shape of
/// `cuda_binary`; a narrow float was decoded to `float` at the leaf.
fn cpu_binary(
    op: BinaryOp,
    a: String,
    b: String,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    let spelled = match dtype {
        // A narrow float has already been promoted to `float` by the leaf, so
        // its arithmetic IS f32 arithmetic.
        ElementKind::F32
        | ElementKind::F32Strict
        | ElementKind::Fp8E4M3FN
        | ElementKind::Fp8E5M2
        | ElementKind::F16
        | ElementKind::Bf16 => match binary_f32(op, a, b) {
            Ok(text) => text,
            Err(e) => return Ok(declined_binary(op, dtype, &e)),
        },
        ElementKind::F64 => match binary_f64(op, a, b) {
            Ok(text) => text,
            Err(e) => return Ok(declined_binary(op, dtype, &e)),
        },
        // Every integer dtype this backend admits routes to the raw-C operator
        // speller. `I16`/`U16` were missing here while `supports_dtype` accepted
        // them, so a NON-INFIX int op (`Shr`, `BitAnd`, …) panicked at a dtype
        // whose `Add` lowered fine — infix arithmetic never reaches this
        // function, so nothing that only exercises `+` can see the gap.
        //
        // `U32` needs no special spelling: `unsigned int >> unsigned int` is
        // already a logical shift in C, which is exactly the semantics the
        // oracle models.
        ElementKind::I32
        | ElementKind::I64
        | ElementKind::I8
        | ElementKind::U8
        | ElementKind::I16
        | ElementKind::U16
        | ElementKind::U32
        | ElementKind::U64
        | ElementKind::Bool
        | ElementKind::I4
        | ElementKind::U4
        | ElementKind::I2
        | ElementKind::U2
        | ElementKind::B1 => binary_int(op, a, b, dtype),
        _ => {
            return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Binary(op),
                dtype,
                why: "no lowering at this dtype in cpu_c v1".to_string(),
            }));
        }
    };
    Ok(Spelling::Spelled(spelled))
}

/// Lower a ternary select for `dtype` on the CPU — REUSES the CUDA
/// identity-cast-pinned C ternary spellers ([`select_f32`]/[`select_f64`]), which
/// are portable C as-is. v1 select is float-only (an int select raises the
/// unresolved cond-observer question), so an integer dtype backstop-panics.
/// `Max`/`Min` for a narrow float whose body only MOVES (KISS-OPS-6.16-0009).
///
/// **Identical control flow to `cfamily::binary_f32`'s arms — the operands are
/// promoted to run the comparison, and the RAW storage value is selected.** The
/// decode is a test, not a conversion of the result, so nothing is rounded and
/// the moved operand reaches the store with its bits intact.
///
/// Storage ctype plus sign / magnitude masks for a narrow float, or `None` when
/// the width is not one this backend spells.
///
/// Derived from the storage type rather than hardcoded: `0x80` is right for an
/// 8-bit element and silently wrong for a 16-bit one, and this backend declines
/// `f16`/`bf16` today only for want of a codec.
fn sign_masks(dtype: ElementKind) -> Option<(&'static str, String, String)> {
    // The MASK VALUES come from core. This used to key off the ctype string
    // while `oracle::raw_sign_masks` keyed off an element width — two
    // derivations of one normative fact, agreeing until one of them stopped.
    // Only the C SPELLING is this crate's business.
    let ct = scalar_ctype(dtype)?;
    let (sign, mag) = unpopped::ir::narrow_sign_masks(dtype)?;
    Some((ct, format!("0x{sign:X}u"), format!("0x{mag:X}u")))
}

/// `neg` / `abs` on the narrow-float bit-move path: a mask, not an `f32` detour.
///
/// KISS-OPS-6.16-0009. `-load(x)` promotes, negates and re-encodes, and the fp8
/// store codecs collapse every NaN to a single constant — so the sign flip this
/// op is defined to perform was being discarded along with the payload. A byte
/// mask is exact for every input, NaN included, and needs no codec at all.
fn cpu_unary_bit_move(op: UnaryOp, x: &str, dtype: ElementKind) -> Result<Spelling, LowerError> {
    let Some((ct, sign, mag)) = sign_masks(dtype) else {
        return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Unary(op),
            dtype,
            why: "the bit-move path needs a known storage width for its sign mask".to_string(),
        }));
    };
    match op {
        UnaryOp::Neg => Ok(Spelling::Spelled(format!("(({ct})(({x}) ^ {sign}))"))),
        UnaryOp::Abs => Ok(Spelling::Spelled(format!("(({ct})(({x}) & {mag}))"))),
        other => Ok(Spelling::Declined(Decline::UnsupportedOp {
            op: DeclinedOp::Unary(other),
            why: format!(
                "{other:?} reached the narrow-float bit-move path, which serves only \
                 the sign-edit unaries Neg/Abs. `is_bit_or_sign_move` admits no other \
                 unary, so this is a routing bug rather than a missing spelling."
            ),
        })),
    }
}

/// Only `Max`/`Min`/`Copysign` are reachable here: [`is_bit_move`] admits nothing else
/// through a `Binary`, so any other op arriving is a plan-gate bug rather than a
/// user error — and it gets a typed decline rather than a panic, per
/// KISS-EMIT-6.8-0004.
fn cpu_binary_bit_move(
    op: BinaryOp,
    a: &str,
    b: &str,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    let p = |x: &str| promote_load_f32(dtype, x);
    let (pa, pb) = (p(a), p(b));
    let cmp = match op {
        // Magnitude bytes from `a`, sign byte from `b`. No comparison, no
        // promotion: this is the whole operation, exactly.
        BinaryOp::Copysign => {
            let Some((ct, sign, mag)) = sign_masks(dtype) else {
                return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                    op: DeclinedOp::Binary(op),
                    dtype,
                    why: "copysign on the bit-move path needs a known storage width for its sign mask".to_string(),
                }));
            };
            return Ok(Spelling::Spelled(format!(
                "(({ct})((({a}) & {mag}) | (({b}) & {sign})))"
            )));
        }
        BinaryOp::Max => ">=",
        BinaryOp::Min => "<=",
        other => {
            return Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Binary(other),
                why: format!(
                    "{other:?} reached the narrow-float bit-move path, which only                      serves Max/Min (KISS-OPS-6.16-0009). `is_bit_move` admits no                      other binary, so this is a routing bug rather than a missing                      spelling."
                ),
            }));
        }
    };
    Ok(Spelling::Spelled(format!(
        "({pa} != {pa} ? {a} : ({pb} != {pb} ? {b} : ({pa} {cmp} {pb} ? {a} : {b})))"
    )))
}

/// Does any node of `body` carry an `ftz` qualifier? (Walks the interned DAG, so it
/// sees every node without a hand-written traversal that could miss a variant.)
fn body_uses_ftz(body: &unpopped::ir::ScalarExpr) -> bool {
    let dag = unpopped::ir::ExprDag::from_expr(body);
    (0..dag.len() as u32).any(|i| {
        matches!(
            dag.node(i),
            unpopped::ir::DagNode::Qualified(_, n) if n.ftz
        )
    })
}

/// Fused multiply-add: C99 `fmaf`/`fma` are specified as ONE rounding of the exact
/// `a*b + c` (a software fallback is used where the hardware has no FMA), which is
/// the contract [`unpopped::ir::ScalarExpr::Fma`] states. Spelling it `a * b + c`
/// instead would let the compiler round the product, or contract it, depending on
/// flags: a different function. Other dtypes decline (the plan gate already
/// rejects them; this is the emitter's independent backstop).
fn cpu_fma(a: String, b: String, c: String, dtype: ElementKind) -> Result<Spelling, LowerError> {
    let spelled = match dtype {
        ElementKind::F32 | ElementKind::F32Strict => format!("fmaf({a}, {b}, {c})"),
        ElementKind::F64 => format!("fma({a}, {b}, {c})"),
        _ => {
            return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Fma,
                dtype,
                why: "Fma is f32/f32s/f64 only in cpu_c v1".to_string(),
            }));
        }
    };
    Ok(Spelling::Spelled(spelled))
}

fn cpu_select(c: String, a: String, b: String, dtype: ElementKind) -> Result<Spelling, LowerError> {
    let spelled = match dtype {
        ElementKind::F32 | ElementKind::F32Strict => select_f32(c, a, b),
        ElementKind::F64 => select_f64(c, a, b),
        // An integer compute dtype tests the condition against zero in its own type and moves
        // the arm unconverted.
        ElementKind::I32 | ElementKind::I64 | ElementKind::U32 | ElementKind::U64 => {
            let t = typed::c_type(dtype).expect("an integer compute dtype has a C type");
            format!("((({c}) != 0) ? ({t})({a}) : ({t})({b}))")
        }
        _ => {
            return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Select,
                dtype,
                why: "no lowering at this dtype in cpu_c v1".to_string(),
            }));
        }
    };
    Ok(Spelling::Spelled(spelled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use unpopped::generate;
    use unpopped::ir::{OpDef, input};
    use unpopped_vocab::{ArchSku, OpCategory, OperandDesc, structure_key};

    /// A binary Elementwise cell whose small `align` defeats vectorization, so
    /// `build_plan` derives [`Schedule::Scalar`] (the path CpuC v1 serves) — the
    /// exact `binary_scalar_key` device-test precedent.
    fn binary_scalar_key(dt: ElementKind, align: u32) -> unpopped_vocab::StructureKey {
        let a = OperandDesc::new(1, &[1 << 20], &[1], dt, align);
        structure_key(OpCategory::BinaryElementwise, &[a, a, a], ArchSku::Sm89)
    }

    /// A unary Elementwise scalar cell (align defeats vectorization).
    fn unary_scalar_key(dt: ElementKind, align: u32) -> unpopped_vocab::StructureKey {
        let a = OperandDesc::new(1, &[1 << 20], &[1], dt, align);
        structure_key(OpCategory::UnaryElementwise, &[a, a], ArchSku::Sm89)
    }

    #[test]
    fn f32_elementwise_emits_portable_serial_c_no_cuda_tokens() {
        // The brief's canonical cell: input(0)*input(1) + input(0).
        let op = OpDef::elementwise(
            "affine",
            2,
            &[ElementKind::F32],
            input(0) * input(1) + input(0),
        );
        let k = generate(&op, &binary_scalar_key(ElementKind::F32, 4), &CpuC);
        let src = &k.source;
        // Exported symbol distinct from the CUDA `baracuda_gen_*`.
        assert_eq!(k.name, "unpopped_cpu_affine_f32");
        // Portable C structure.
        assert!(
            src.contains("#include <math.h>"),
            "missing math.h in:\n{src}"
        );
        assert!(
            src.contains("void unpopped_cpu_affine_f32("),
            "missing plain void signature in:\n{src}"
        );
        assert!(
            src.contains("const float* in0,"),
            "missing plain (non-__restrict__) input pointer in:\n{src}"
        );
        assert!(
            src.contains("float* out,"),
            "missing output pointer in:\n{src}"
        );
        assert!(src.contains("long long n)"), "missing n arg in:\n{src}");
        // The SERIAL loop + store (not a grid-stride kernel).
        assert!(
            src.contains("for (long long i = 0; i < n; ++i)"),
            "missing serial loop in:\n{src}"
        );
        assert!(src.contains("out[i] ="), "missing store in:\n{src}");
        // The infix body — byte-identical to the neutral driver's output.
        assert!(
            src.contains("out[i] = ((in0[i] * in1[i]) + in0[i]);"),
            "missing infix body in:\n{src}"
        );
        // NONE of the CUDA launch harness tokens.
        for tok in [
            "blockIdx",
            "threadIdx",
            "__global__",
            "__restrict__",
            "gridDim",
        ] {
            assert!(!src.contains(tok), "CUDA token `{tok}` leaked into:\n{src}");
        }
    }

    #[test]
    fn rsqrt_spells_portable_one_over_sqrt_not_the_cuda_intrinsic() {
        use unpopped::ir::UnaryOp;
        // f32: 1.0f/sqrtf, never rsqrtf.
        let op32 = OpDef::elementwise("rs", 1, &[ElementKind::F32], input(0).unary(UnaryOp::Rsqrt));
        let k32 = generate(&op32, &unary_scalar_key(ElementKind::F32, 4), &CpuC);
        assert!(
            k32.source.contains("out[i] = (1.0f/sqrtf(in0[i]));"),
            "f32 rsqrt not respelled 1.0f/sqrtf in:\n{}",
            k32.source
        );
        assert!(
            !k32.source.contains("rsqrtf"),
            "CUDA rsqrtf intrinsic leaked in:\n{}",
            k32.source
        );
        // f64: 1.0/sqrt, never rsqrt.
        let op64 = OpDef::elementwise("rs", 1, &[ElementKind::F64], input(0).unary(UnaryOp::Rsqrt));
        let k64 = generate(&op64, &unary_scalar_key(ElementKind::F64, 8), &CpuC);
        assert!(
            k64.source.contains("out[i] = (1.0/sqrt(in0[i]));"),
            "f64 rsqrt not respelled 1.0/sqrt in:\n{}",
            k64.source
        );
        assert!(
            !k64.source.contains("rsqrt("),
            "CUDA rsqrt intrinsic leaked in:\n{}",
            k64.source
        );
    }

    #[test]
    fn reused_math_fn_stays_portable_c99() {
        use unpopped::ir::BinaryOp;
        // A reused speller (powf) rides straight through — proving the CUDA
        // spellers are portable C and are shared, not re-implemented.
        let op = OpDef::elementwise(
            "p",
            2,
            &[ElementKind::F32],
            input(0).binary(BinaryOp::Pow, input(1)),
        );
        let k = generate(&op, &binary_scalar_key(ElementKind::F32, 4), &CpuC);
        assert!(
            k.source.contains("out[i] = powf(in0[i], in1[i]);"),
            "reused powf speller missing in:\n{}",
            k.source
        );
    }

    #[test]
    fn supports_the_halves_and_the_real_compute_dtypes() {
        // The halves were the documented v1 decline ("no CPU half codec yet")
        // until 0.15.0 gave them one (`cfamily::half_helpers`).
        assert!(
            CpuC.supports_dtype(ElementKind::F16, ArchSku::Sm89.into())
                .is_supported()
        );
        assert!(
            CpuC.supports_dtype(ElementKind::Bf16, ArchSku::Sm89.into())
                .is_supported()
        );
        // The real compute dtypes are supported. `U32` is among them now: it
        // was previously excluded as "index/address only", a restriction
        // inherited from the CUDA backend on circular reasoning.
        for dt in [
            ElementKind::F32,
            ElementKind::F64,
            ElementKind::I32,
            ElementKind::I64,
            ElementKind::I8,
            ElementKind::U8,
            ElementKind::U32,
        ] {
            assert!(
                CpuC.supports_dtype(dt, ArchSku::Sm89.into()).is_supported(),
                "{dt:?} should be supported"
            );
        }
    }

    #[test]
    #[should_panic(expected = "scalar contiguous path")]
    fn declines_non_scalar_schedule() {
        // A V4-aligned contiguous binary f32 op keys Schedule::Vectorized, which
        // CpuC v1 does not serve — it must panic clearly, not mis-emit.
        let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
        let _ = generate(&op, &binary_scalar_key(ElementKind::F32, 256), &CpuC);
    }
}
