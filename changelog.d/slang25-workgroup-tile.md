kind: `MemorySpace::WorkgroupTile`, a tile held by the whole block (Slang row 25)
---
`MemorySpace::WorkgroupTile` (`AllocDecl::workgroup_tile`) is an opaque tile held by the whole block instead of one
subgroup, used by the same `TileLoad`, `TileMma`, `TileFill` and `TileStore` statements. The tiles of one `TileMma`
have one holder. IR, checker and oracle: in the oracle a `TileStore` is written once, by the block's first thread. No
emitter in this repository spells it. `MemorySpace::is_tile` answers for both kinds. Tests: `tests/kernel_tile_workgroup.rs`.
