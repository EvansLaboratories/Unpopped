kind: additive: `TileMma` takes an `F16` or `BF16` accumulator (ROADMAP U72)
---
`Stmt::TileMma` now accumulates in `F16` or `BF16` when A and B are `F16`/`BF16` (the WMMA `.f16` accumulator, Apple's
`half` `simdgroup_matrix`): exact `f64` products, `C` plus the products in ascending `k`, one rounding to the accumulator
type, as `Stmt::Mma`'s half-width accumulator does. An `F32` or `F64` operand with a half accumulator stays refused; the
refusal's `why` text changed to name the third admitted form. Tests: `tests/kernel_tile_half_accum.rs` (red before the
change; its inputs separate one rounding from per-step and through-`f32` rounding) and four shapes in
`tests/kernel_tile_mma_shapes.rs`. `unpopped-cpu-c` still declines every tile statement.
