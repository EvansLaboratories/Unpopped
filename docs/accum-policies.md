# Accumulation policies for a contraction (ROADMAP U7 S1a)

Status: **built in the oracle** (0.42.23): `AccumSpec::{Tf32, Tf32x3, Bf16x3, Bf16x6, F16Accum}` (`Bf16x6` added later), each with a `k_step`; and the integer pair `Int32` / `Int32Sat { k_step }` (U7 S1b, PM 2026-11-09). Rulings: PM, 2026-11-03
(`docs/options-u7-mma-atoms.md`, all six as recommended). **Unpopped extension, not KISS**: KISS pins no accumulator width
(KISS-OPS-6.0-0004 makes a float contraction order-invariant, compared under a tolerance) and has no policy beyond the two-valued
`MathFidelity`. To be proposed upstream, as KISS#768/#769 were.

## What a policy is

A **precision policy**, never an operator choice: the contraction is still a sum over `K` (`accumspec_is_a_precision_policy_and_never_an_operator_choice`
in `ir.rs` pins that). A policy states how a tensor core differs from an `f64` sum, as a *model of the structure*, not of a chip:

1. **Input conversion**, exact and stated per policy.
2. **Products** of converted inputs, exact in `f64`.
3. **A narrow accumulator** rounded after every `k_step` contracted elements:
   `acc = round(acc + sum_of_the_step's_products)`, steps ascending, the last step possibly shorter, the sum inside a step in
   ascending order in `f64`. The bytes of the oracle are therefore deterministic.

| Policy | Operands | Conversion | Product | Accumulator `acc` (unit roundoff `u`) |
|---|---|---|---|---|
| `Tf32 { k_step }` | `F32` | each input to TF32: 10 explicit mantissa bits, ties away from zero (`cvt.rna.tf32.f32`) | `tf32(a) * tf32(b)` | `f32` (`2^-24`) |
| `Tf32x3 { k_step }` | `F32` | head `h = tf32(x)`, remainder `l = tf32(x - h)` | `ah*bh + ah*bl + al*bh` (the `al*bl` term is dropped) | `f32` |
| `Bf16x3 { k_step }` | `F32` | as `Tf32x3` with `bf16` (nearest even) for head and remainder | same | `f32` |
| `Bf16x6 { k_step }` | `F32` | three `bf16` parts: `x0 = bf16(x)`, `x1 = bf16(x - x0)`, `x2 = bf16(x - x0 - x1)` | the six `xi*yj` with `i + j <= 2` | `f32` |
| `F16Accum { k_step }` | `F16` | none (the operands are `f16`) | `a * b` | `f16` (`2^-11`), nearest even, overflow beyond 65520 is infinite |
| `Fp8FastAccum { k_step, promote_every, mantissa_bits }` | `Fp8E4M3FN` or `Fp8E5M2` | none | `a * b`, exact | an imprecise accumulator of `mantissa_bits` explicit mantissa bits (1 to 23, nearest even), rounded after every `k_step` elements; every `promote_every` steps and at the end it is added into an `f32` accumulator (rounded to `f32`) and cleared |
| `Int32` | `I8` or `U8` (each operand its own signedness) | none | `a * b`, exact | `i32`, wrapping: the exact sum modulo `2^32`, in any order |
| `Int32Sat { k_step }` | `I8` or `U8` | none | `a * b`, exact | `i32`, clamped into `[-2^31, 2^31-1]` after every `k_step` elements (PTX `.satfinite` per `mma`), so a later negative product lowers a saturated value |

The integer policies need the cell to say so: the key carries `wdt` (the weight dtype, `I8` or `U8`), an `I32` accumulator (`CellFacts::accumulator`) and an `I32` output, the op's `out_dtype` is `Some(I32)`, and the epilogue is the identity `Reduced(0)` or `Reduced(0) + Input(i)` with `Input(i)` an ordinary `I32` source C (`Int32` wraps the sum to 32 bits, `Int32Sat` clamps it into the `i32` range; `tests/contraction_int32_source_c.rs`). Any other epilogue, or a C of another dtype, is declined. Anything else is `ContractionDecline::IntegerPolicyMismatch` with the reason. The structure key already carried `wdt`/`acc`/`out`, so **no key change was needed**: the S1b premise ("mixed dtypes need a key bump") held for the weight dtype of a float cell, not for this integer path. Integer results are exact, so an emitter is compared byte for byte (bound 0).

`k_step` is the atom's K (8 for an `m16n8k8` TF32 atom, 16 for `m16n8k16` in `f16`); at least 1 (the plan gate refuses 0, and a policy
whose operand dtype does not fit the key: `ContractionDecline::AccumPolicyMismatch`). `WideFloat` (the default) is unchanged.

Edge cases, all consequences of the arithmetic and tested: a NaN input gives NaN; an infinite input stays infinite under `Tf32` and
becomes NaN under the `x3` forms (the remainder `x - head` is `inf - inf`, as the published 3xTF32 and bf16x3 algorithms compute it); an
accumulator that overflows its type is infinite; a value that rounds up past the largest finite `f32` while converting to TF32 is infinite.

**Accumulate-into-C (S1a-2, 0.42.24):** a contraction's extra input may be a full `[M,N]` C, read at `[m,n]` in the epilogue, after the K-sum, in the wide type; under a policy that is *not* the hardware's `D = A.B + C` with C as the initial accumulator (that form, with its `u*|C|` bound, is `Stmt::Mma`'s, S2).

**`Fp8FastAccum` (U56, PM 2026-11-25):** the earlier hold ("no hardware model is documented, so none is built", PM 2026-11-09) was lifted: a gap is a row. It is stated as a **policy by the parameters fast-accumulate FP8 kernels document in software, never as a claim about a chip**: CUTLASS's `mma_promotion_interval` is `promote_every` (in `k_step`s) and Triton's `max_num_imprecise_acc` is `promote_every * k_step` elements; `mantissa_bits` is the declared width of the imprecise accumulator, chosen by the caller. A zero `k_step` or `promote_every`, or `mantissa_bits` outside 1..=23, or a non-FP8 operand is `ContractionDecline::AccumPolicyMismatch`. The result is stored in the operand dtype today (a wider `D` is U46); `tests/contraction_fp8_fast_accum.rs` checks planning, the declines and results an FP8 output holds exactly, and the number model is checked over a broad corpus by `oracle/accum_policy.rs`'s unit tests against a reference that rounds integers by bit length.

**Not modelled by the kernel lift**: `lift_contraction_opdef` declines every policy but `WideFloat`
(typed), so `unpopped-cpu-c` has no policy reference yet.

## The declared bound, per emitter (PM, 2026-11-03: stated before any emitter claims conformance)

An emitter's result `r_E` is compared with the oracle's model result `r_O` under the **declared bound**

```
|r_E - r_O|  <=  B(P) = ( gamma_K + gamma_s ) * S  +  d(P) * S          gamma_n = n*u / (1 - n*u)
```

where `K` is the contracted length, `s = ceil(K / k_step)` the number of steps, `u` the accumulator's unit roundoff (table above),
`S = sum |ã_i b̃_i|` over the *converted* inputs, and `d(P)` the term the model drops: `0` for `Tf32`, `F16Accum` and `Fp8FastAccum`, `2^-22` for `Tf32x3`
(`al*bl <= (2^-11)^2 |a||b|`), `2^-18` for `Bf16x3`, `2^-22` for `Bf16x6` (the dropped `x1*y2 + x2*y1 + x2*y2`, each part at most `2^-8` of the one before). The reasoning: the oracle rounds `s` times, so it is within `gamma_s S` of the exact
sum of converted products; an emitter may associate inside a step in any order and in the accumulator type, so up to `K` roundings,
`gamma_K S`; the two bounds add; the `x3` forms add what the model drops. For `Fp8FastAccum` the bound is `B = 2 ( gamma_n(u_m) + gamma_P(2^-24) ) * S` with `n = promote_every * k_step` elements per promotion, `u_m = 2^-(mantissa_bits+1)` and `P = ceil(K / n)` promotions: each of the emitter and the oracle is within `gamma_n(u_m) S` of the exact sum inside the promoted segments (the segments partition `S`) plus `gamma_P(2^-24) S` across promotions, so the two differ by at most twice that (the triangle inequality). The bound is a **ceiling**, not a promise that any chip is that
bad. Non-finite results must agree in kind: a NaN where the oracle has NaN, the same infinity where it has an infinity.

| Emitter | Policies it may claim | Bound it states today | Evidence required to claim |
|---|---|---|---|
| The oracle (`oracle/accum_policy.rs`) | all of them | `0` (it is the definition) | `tests/contraction_accum_policy.rs`: a reference written independently of the oracle |
| `unpopped-cpu-c`, via the kernel lift | none yet (the lift declines policies) | none | when the lift models a policy it reproduces the arithmetic, so `B = 0`, byte for byte, and the claim needs a compiled-C differential against the oracle |
| A device emitter (Baracuda, Fuel, Vulkane, Bonefish) | none today | none | a test, in that emitter's repo, showing results within `B(P)` of the oracle on the corpus of `tests/contraction_accum_policy.rs` and on its own shapes, naming the K range and the chip; a policy it does not run is not claimed |

An emitter that claims `P` without a stated `B` is not conformant; an emitter with a tighter bound states it in its row.

## Mapping to KISS

KISS-OPS-6.17 owns `MathFidelity = {bit-stable, reduced-mantissa-permitted}`. Every policy above except `WideFloat` is
`reduced-mantissa-permitted` (a reduced-width input conversion or a narrow accumulator); `WideFloat` computes in a wider type than the
operands and is, for KISS's purposes, what a conforming reader gets by default. KISS has no way to say *which* reduced form, so the
policies are the finer vocabulary, and the bound above is the finer comparator. The proposal to KISS waits for the first slice that
carries an emitter's claim.

## A finding recorded here

`half::f16::from_f64` (half 2.7.1; measured with rustc 1.98.0 on `x86_64-pc-windows-msvc`, no F16C) mis-rounds some values near a tie, about 60 per million random `f64` with default features and about 495 per million with `default-features = false` (the workspace setting). The example `0.04518128032270489`, which sits just above a tie, is wrong only with `default-features = false`: it is 1480.5002 quanta of
`2^-15` from zero, so it rounds up to `0.045196533203125`, and `half` returns `0.045166015625`. The oracle's `f64` to `f16` rounding is
tested against exact integer arithmetic over a 200 000-value sweep and the boundaries, and against `half`'s `from_f32` path (trustworthy
for a value an `f32` holds exactly) over 200 000 `f32` bit patterns. Any emitter or consumer that converts `f64` to `f16` through `half::f16::from_f64` should know.
