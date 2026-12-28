kind: **BREAKING**: `Stmt::WgmmaSparse`, the sparse warpgroup multiply (IR and checker)
---
`Stmt::WgmmaSparse { op, meta, sel }` is `wgmma.mma_async.sp` (PTX ISA 9.5 9.7.17.6): the `Wgmma` in `op` with a
structured-sparse `A`. `K` is twice the dense one (so is a `B` row), `A` is stored packed, `meta` is the thread's
`.b32` metadata and `sel` the sparsity selector. `Stmt` is exhaustive, so a consumer's `match` needs a new arm.

NVIDIA only: the interpreter and `unpopped-cpu-c` refuse it by name, and no emitter in this repository prints it.
The fixture table gains `WgmmaSparse`. Verified by `tests/kernel_wgmma_sparse.rs`; there is no result to compare.
