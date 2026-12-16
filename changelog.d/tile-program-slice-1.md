kind: feat: a block-level `TileProgram` and its lowering to a thread kernel (U65 option B, first slice)
---
`unpopped::tile_program` adds a block's program over tiles of one length (element-wise operations, `where`, masked load and store, a whole-tile `sum` with a stated tree order), a checker, an array interpreter, and `lower_block_spmd`, which returns an ordinary `KernelFn`; the lowered kernel on the launch oracle equals the interpreter. `dot` and `trans` decline by name. Additive: no existing type or emitter changes.
