<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# `multimem` refusals reviewed as gaps (ROADMAP U24)

Written 2026-11-29 by `unpopped-leaves`. Source: the PTX ISA 9.5, section 9.7.10.15 (`multimem.ld_reduce`, `multimem.st`, `multimem.red`), read from the published HTML
(`docs.nvidia.com/cuda/parallel-thread-execution/index.html`, fetched whole and searched locally, 2026-11-29). The row's rule: each refusal needs its PTX form checked
against the ISA; where none exists the refusal gets a recorded reason, otherwise it is built. A refusal is a decline, so no patent question arises.

## What the ISA says (quoted syntax)

- `multimem.ld_reduce{.ldsem}{.scope}{.ss}.op.type d, [a];` integer `.type = { .b32, .b64, .u32, .u64, .s32, .s64 }`, `.op = { .min, .max, .add, .and, .or, .xor }`;
  floating `.op = { .min, .max, .add }`, `.type = { .f16, .f16x2, .bf16, .bf16x2, .f32, .f64, .e5m2.., .e4m3.. }`. Valid `.op` by type: `.add` on `.u32, .u64, .s32`, the
  half types, `.f32`, `.f64`, the FP8 types; `.min`/`.max` on `.u32, .s32, .u64, .s64`, the half types, the FP8 types (**not `.f32`, not `.f64`**).
- `multimem.red{.redsem}{.scope}{.ss}.op.type [a], b;` `.redsem = { .relaxed, .release }`, `.scope = { .cta, .cluster, .gpu, .sys }`; floating `.redop = { .add }`
  over `.f16, .f16x2, .bf16, .bf16x2, .f32, .f64`. It has no destination operand.
- Floating forms: "the size of the specified type along with `.vec` must equal either 32-bits or 64-bits or 128-bits" (`.f64` takes no `.vec`).

## The row's refusals, decided

| Refusal | Decision | Why |
|---|---|---|
| `ld_reduce` on `I64`, `U64` | **admitted** (`Add`, `Min`, `Max`) | `.u64`/`.s64` `min`/`max`, `.u64` `add`; `I64` `Add` is `.add.u64`, the same bits |
| `ld_reduce` on `F64` | **`Add` admitted** | `.add.f64` |
| `ld_reduce` `Min`/`Max` on `F32`, `F64` | **refused, reason recorded** | the ISA's `.min`/`.max` list has no `.f32` or `.f64` |
| `ld_reduce` on 8-bit integers | **refused, reason recorded** | no integer type narrower than 32 bits (the FP8 types are 8-bit floats: see below) |
| `red` with an old value | **refused, reason recorded** | the instruction has no destination operand |
| `red` with `Relaxed` | **admitted** | `.relaxed` |
| `red` with `Acquire`, `AcqRel`, `SeqCst` | **refused, reason recorded** | `.redsem` is `.relaxed` or `.release` |
| `red` at `Block`, `Cluster`, `Device` | **admitted** (with `System`) | `.cta`, `.cluster`, `.gpu`, `.sys` |

The oracle already computed all of it (a 64-bit integer wraps on `Add`; `F64` `Add` is `f64`); the cpu-c serial C agrees (`kernel_multicast_emit_agrees.rs`). Order and scope
are read by the oracle's race detector as for any atomic: a narrower scope is a `DataRace` when two devices' reductions meet on the same element, and runs when they do not.

## U24b: the bitwise ops and the 64-bit `red` (built after the first slice)

`And`, `Or`, `Xor` on `I32`/`U32`/`I64`/`U64` for `ld_reduce` and `red` (`.b32`/`.b64`), `red` `Add`/`Min`/`Max` on `I64`/`U64`, and `red` `Add` on `F64` are admitted;
`tests/kernel_multicast_gaps.rs` checks every integer op on 32- and 64-bit elements against a host fold, and the cpu-c serial C agrees. A float `.redop` is `.add` only, so a
float `And`/`Or`/`Xor` stays refused, and no exchange, increment or decrement exists for either instruction.

## Forms the ISA has that are not built (open gaps, additive when built)

- The FP8 types (`.e5m2`, `.e4m3` and their `x2`/`x4` packs; sm_100a and later): the scalar 8-bit element has no form, only a pack or a `.vN`, so they need packed lanes.
- `.acc::f32` / `.acc::f16` (a different accumulation precision than the element's), and `.vN` vector forms.

## A finding for the emitters (not changed here)

The ISA lists no scalar `.f16` or `.bf16` multimem form: with no `.vec`, only `.f16x2`, `.bf16x2`, `.f32`, `.f64` and the FP8 packs are allowed, and a 16-bit
type needs `.v2` or wider. The checker has admitted a scalar `F16`/`Bf16` `Store`, `red` `Add` and `ld_reduce` (U12b, U14) and the oracle gives them a meaning, so an
emitter must pair elements (`.f16x2` or `.v2.f16`) and say what it does with the odd element; it is the emitter's call, and nothing here removes an admitted form.
The ISA's own example list shows `multimem.red.relaxed.gpu.max.f64`, which its `.redop = { .add }` syntax does not allow: the table is followed, not the example.

Patent: standard ISA instructions already in the checker, and refusals; none read for a refusal.
