kind: a block-level program may reduce a whole tile by max, min or product as well as sum (U65 slice 0)
---
`TileExpr::Max`, `Min` and `Prod` fold a tile through the same stated-order `Shared` tree as `Sum`. `Max` and `Min` follow the IR rule (a NaN wins, the earlier operand is kept on a tie). The lowered kernel equals the array interpreter bit for bit (`tests/tile_program.rs`).
