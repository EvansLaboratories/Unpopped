kind: **BREAKING**: `Stmt::TileMap`, elementwise register fragment values
---
`Stmt::TileMap` computes a tile value elementwise from tile values of the same extents (`ScalarExpr::Input(n)` is the element of the `n`th operand), all reads before all writes. `KernelFn::resolve_aggregates` lowers it to scalar loads and stores; `unpopped-cpu-c` refuses the statement by name, and an emitter needs a match arm.
