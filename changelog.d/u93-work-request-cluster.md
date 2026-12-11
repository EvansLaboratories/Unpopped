kind: **BREAKING**: `Stmt::WorkRequest` in a clustered launch; results of the grid-sharing statements differ between blocks
---
`Stmt::WorkRequest` now says what it does in a launch with clusters (Triton union row 60, ROADMAP U93): a whole cluster is
taken over, all blocks of the asking cluster execute the statement together, `granted` is the same in all of them, and each
receives the index of the block at its own place in the taken cluster. `check_kernel` refuses one whose control depends on
the block index there. No new statement; only an NVIDIA emitter lowers it, as before.

`check_kernel` treats the results of `Stmt::WorkRequest`, `Stmt::StreamKShare` and `GridRegisterOp::Take` as differing
between blocks: a barrier across blocks under `if` on one of them is `KernelError::BarrierDivergent`. Verified in
`tests/kernel_grid_work.rs`.
