kind: **BREAKING**: `check_kernel` refuses three tile programs it accepted
---
Three programs passed the checker and had no single meaning. A tile statement with an operand (place index, row stride,
origin or fill value) that differs between the holders of the tile left each lane with a different tile, and a
`TileStore` wrote only the first lane's. A tile statement after a `Return` that some holders took could silently skip
the store. A `Tile` or `Tensor` allocation passed to a callee as a buffer was reached there with ordinary loads and
stores. All three are now refused. Tests: `tests/kernel_tile_workgroup.rs`.
