kind: feat!: bulk copies into another block or a peer device, and their reduce-on-store forms (U94)
---
Breaking: `Stmt` gains two variants.

* `Stmt::CopyBulkReduce`: a bulk copy from `Shared` into global memory (this device's or a peer's) that combines each
  element with an `AtomicOp` (`cp.reduce.async.bulk`). It joins the same bulk group as `CopyBulkStore`.
* `Stmt::CopyBulkCluster`: a bulk copy into another block's `Shared` memory, plain or reducing, completing on an
  `mbarrier` of that block.
* `Stmt::CopyBulkStore` now accepts a `Place::Peer` destination.

Only an NVIDIA emitter lowers these. The interpreter and `unpopped-cpu-c` refuse them by name.
