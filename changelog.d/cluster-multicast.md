kind: **BREAKING**: `Stmt::MbarCluster` and `Stmt::CopyBulkMulticast`, barrier operations and bulk copies that reach other blocks of a cluster
---
`Stmt::MbarCluster { bar, op, target }` applies an `mbarrier` arrive (with or without `expect_tx`), expect-tx or
complete-tx to the barrier at the same offset in another block of the cluster (`MbarClusterTarget::Block`) or in every
block a mask names (`MbarClusterTarget::Mask`, the `.multicast::cluster::32b` form). `Stmt::CopyBulkMulticast` is the
bulk copy from global to shared memory with `.multicast::cluster`. Only an NVIDIA emitter lowers them; the interpreter
and `unpopped-cpu-c` refuse them by name. The tensor-map form of the multicast copy is not modelled. Breaking because
`Stmt` gains two variants. ROADMAP U93, U83.
