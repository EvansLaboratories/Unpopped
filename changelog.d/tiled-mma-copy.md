kind: `TiledMma` and `TiledCopy` (union rows CuTe 26 and 30, CUTLASS 87)
---
`unpopped_vocab::layout_algebra::{TiledMma, TiledCopy}`: an MMA atom or thread grid, and a tile copy, as thread-value layouts,
with `partition_A`/`B`/`C` and `partition_S`/`D` as methods and `TiledMma::repeat` for a thread grid of atoms. Vocabulary
only: no new statement, no IR or emitter change. Checked against hand-written element formulas, and the CuTe 26 and 31 recipe
kernels also run over partitions taken from the object.
