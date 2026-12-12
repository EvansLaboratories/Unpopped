kind: **BREAKING**: `Stmt::TileConvert`, a tile converted between layouts (ROADMAP U106)
---
New statement `Stmt::TileConvert { d, a }`: element `(r, c)` of the tile `d` becomes element `(r, c)` of the tile `a`. A tile
states no layout in the IR, so no value changes; it marks where a target that holds the two tiles differently moves the
elements. The tiles agree in shape, element type, bit operation, TF32 marking and holder (subgroup or workgroup). The oracle
runs it; the C emitter declines it with the other tile statements. Verified by `tests/kernel_tile_convert.rs`.
