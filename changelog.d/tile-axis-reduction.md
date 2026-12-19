kind: a block-level program may use a rank-2 tile with row and column indices and a reduction along one axis (U65 slice 1)
---
`TileProgram::with_cols`, `TileExpr::Row`/`Col` and `RowReduce`/`ColReduce` (sum, max, min, product): each row is folded left to right, each column top to bottom, through a `Shared` copy and one ordinary barrier. The lowered kernel equals the array interpreter bit for bit (`tests/tile_program_axis.rs`).
