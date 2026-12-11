kind: **BREAKING**: tensor-map copies, tile prefetch, and changing a tensor map
---
`Stmt::CopyTensor { dst, src, map, coords, bar }` copies one tile of the tensor in buffer `src` into a `Shared` array,
taking the shape from a host-built 128-byte tensor map and completing on an `mbarrier`; `Stmt::PrefetchTensor` brings
the same tile into L2 (ROADMAP U82). `Stmt::CopyTensorStore` is the other direction, from `Shared` into the tensor,
joining the thread's bulk group, with an optional reduce operation. Both copies have the im2col mode (`im2col_offsets`
on the load, `im2col` on the store).

`Stmt::TensorMapReplace { map, field }` changes one `TensorMapField` of a tensor map in global or `Shared` memory
(`tensormap.replace`). `Stmt::TensorMapFence { scope, acquire }` is the release or acquire between ordinary accesses
and the tensormap proxy, and `Stmt::TensorMapCopyFence { dst, src, scope }` copies a map from `Shared` to global
memory and releases it (`tensormap.cp_fenceproxy`).

Only an NVIDIA emitter lowers these: the CPU interpreter and `unpopped-cpu-c` refuse them by name. An exhaustive match
on `Stmt` needs six new arms.
