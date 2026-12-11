kind: **BREAKING**: `Stmt::GatherTensor` and `Stmt::ScatterTensor`, four-row tensor-map copies
---
`Stmt` is exhaustive, so two new statements are a breaking addition. `GatherTensor` copies four program-chosen rows of a
two-dimensional tensor into a `Shared` tile and completes on an mbarrier, as `CopyTensor` does; `ScatterTensor` writes a
tile into four rows and joins the thread's bulk group, as `CopyTensorStore` does. The checker takes the rules of those two
(a readable or writable tensor, a `Shared` side of its element type, a 64-bit barrier, integer coordinates). There is no
reducing scatter. Only an NVIDIA emitter lowers either; the interpreter and `unpopped-cpu-c` refuse them by name.
