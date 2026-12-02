kind: additive: a tile can be flagged TF32 (ROADMAP U73)
---
`TileShape` (non-exhaustive) gains `tf32: bool`, made with `AllocDecl::tf32_tile(name, rows, cols)`: an `F32` tile whose
elements `TileMma` rounds to 10 mantissa bits, ties away from zero (the tf32 atoms' rule), before the products: the
`wmma` `f32.tf32.tf32.f32` form. A and B are both flagged or neither, C and D are plain `F32`. Not written to JSON when
false. `unpopped-cpu-c` still declines every tile statement. Tests: `tests/kernel_tile_tf32.rs`.
