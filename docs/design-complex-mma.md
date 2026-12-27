# Complex MMA (ThunderKittens row 20): what the source does and a proposal

Status: **proposal, no code** (pm-kernels 2026-12-27: write the note, then wait for a ruling). Row: union row ThunderKittens 20,
"complex MMA". It had no ROADMAP row before this note.

## Source read

- Repository `HazyResearch/ThunderKittens`, commit `c581269aed59c7c3ee1b54fa8b42f7bac563c343` (main on 2026-12-27), licence
  **MIT** (`LICENSE`, "Copyright (c) 2024-2026 HazyResearch"). Nothing is copied or ported here; the note describes what
  the files do. Anything later ported keeps that notice and credit.
- `include/ops/group/mma/warp.cuh` lines 987-1075 ("COMPLEX INPUTS"): the warp-level complex `mma_AB`, for half
  (`crt_hf`, half accumulator) and for bf16 inputs with an `F32` accumulator (`crt_fl`, `crt_bf`).
- `include/ops/group/mma/warpgroup.cuh` lines 512-1166: the warpgroup-level complex forms (WGMMA, register or shared `A`,
  shared `B`); the option list at the head of that block marks the `AB`, `ABt`, `AtB`, `AtBt` variants `[TODO]`.
- `include/types/register/crt.cuh`: a complex register tile is two real tiles, `real` and `imag`.
- Not read: the tests under `tests/group/mma/*/complex/` (fp16/fp16, fp32/bf16, fp32/fp16 accumulators).

## What it computes

There is **no complex MMA instruction** (PTX ISA 9.5 has none). ThunderKittens holds a complex tile as separate real and
imaginary real tiles and issues four real MMAs into the same two accumulators:

```
d.re = c.re ; d.im = c.im                         (copy the accumulator in)
d.re += a.re * b.re          (real MMA, K-chain)
d.re += (-a.im) * b.im       (real MMA; the sign is put on A's imaginary tile first)
d.im += a.re * b.im          (real MMA)
d.im += a.im * b.re          (real MMA)
```

So, per element, `re = c.re + sum(a.re*b.re) - sum(a.im*b.im)` and `im = c.im + sum(a.re*b.im) + sum(a.im*b.re)`, but **each
real MMA rounds once to the accumulator type**, so a part is rounded twice (once per MMA call), in the order above. The
warpgroup form issues the same four chains with `base::rt_st<-1>` for the negated one, so its order is: all `re*re`
over `k`, then all `im*im` (negated), then the imaginary part.

**A defect in the source, for whoever reads it next.** The half-precision warp form (`warp.cuh` line 1019) negates
`a.imag` by multiplying with the constant `0xFB80`, commented "-1 in float16". As an IEEE binary16 `0xFB80` is
**-61440**, not -1 (`-1` is `0xBC00`); the bf16 form (`0xBF80`) is -1 as written. We have not run it; if the half form is
wrong in TK, a result ported from it would be wrong too. Not our code, not filed upstream by this lane.

## Proposal

**A recipe over real tiles, not a new statement.** Everything above is expressible with statements that already exist:

1. Negate the imaginary `A` tile into a scratch tile: `TileAxpby { d: neg, x: a.im, alpha: -1, beta: 0 }` (or
   `TileConvert` plus an axpby; the sign flip is exact in F16/BF16, so no rounding is added).
2. Four `Stmt::TileMma` in the order above, `c` and `d` being the accumulator tiles, so the oracle's contract (products
   exact, summed ascending in `k`, rounded once to the accumulator per statement) gives **the same two roundings per
   part as the source**, by construction.

Why a recipe: (a) it reproduces the source's rounding exactly, with no new semantics to defend; (b) no new IR statement,
no new checker, no emitter work, and every emitter that lowers `TileMma` lowers it; (c) a "complex" statement that rounds
once per part would be a *different, more accurate contract* than any hardware path (two MMAs cannot be fused), so it would
be an invention. The cost: the recipe is a helper that builds a statement list, so the checker sees four ordinary
`TileMma`s and cannot know they are a complex product (no complex-aware diagnostics).

Supported by the existing `TileMma` rules (`kernel_check/tile.rs`): operands F16 or BF16 with an F32 accumulator, or F16
or BF16 operands with the same half accumulator (the `crt_hf` form).

## Open questions for a ruling (none decided here)

1. **Recipe or statement?** The proposal is the recipe. A statement would be needed only if a target has a native complex
   multiply-accumulate (none known; no PTX source) or if a complex-aware checker is wanted.
2. **Planes or a complex element?** The recipe keeps `real` and `imag` as two real tiles (as the source does). The
   `Complex64`/`Complex128` element kinds stay out of tiles.
3. **The negation.** Recipe: an exact sign flip of the imaginary `A` tile (axpby with alpha -1). The alternative, flipping
   the sign of the accumulate (subtract), has no `TileMma` form.
4. **Warpgroup and shared-operand forms** (the WGMMA complex forms): out of the first cut; they are the same four chains
   over `Stmt::Wgmma`, which exists.

## Not in scope

No sparse, `.ws`, collector, tensor-memory-operand or other held form. No code until the ruling.
