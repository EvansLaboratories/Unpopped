kind: **BREAKING**: tiled copy and MMA objects (`KernelFn::tiled_copies`, `KernelFn::tiled_mmas`) and their thread partitions
---
`TiledCopyDecl` and `TiledMmaDecl` declare which thread holds which values; `TileFrom::CopyPartition` and `TileFrom::MmaPartition` cut one thread's values as a tile. Both are exact-fit. `TileFrom` gains two variants. Lowered by `KernelFn::resolve_aggregates` like every tile value.
