kind: **BREAKING**: `Stmt::TileShape`, shape operations on opaque tiles
---
`Stmt::TileShape { d, op }` writes a tile from other tiles or from a sequence: `TileShapeOp::Slice`, `Concat`,
`Interleave`, `Flip`, `Reshape`, `Gather` (elements picked along an axis by an `I32` tile of positions) and `Arange`
(`I32`, wrapping). Shapes are static, the statement is reached in uniform
control, and it names no lane layout. The checker and the CPU oracle implement it; `unpopped-cpu-c` refuses it by name
with the other tile statements, and no emitter lowers it. `Stmt` is exhaustive, so a consumer that matches it needs a new
arm. Tests in `crates/unpopped/tests/kernel_tile_shape.rs`. Union rows Triton 2 and Triton 13.
