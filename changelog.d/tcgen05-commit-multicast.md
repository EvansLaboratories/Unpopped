kind: **BREAKING**: `Stmt::Tcgen05CommitMulticast`, `tcgen05.commit` arriving on barriers across a cluster
---
`Stmt::Tcgen05CommitMulticast { bar, cta_mask, mask32 }` is `tcgen05.commit` with `.multicast::cluster` (PTX ISA 9.5
9.7.18.12.1): after the thread's earlier asynchronous `tcgen05` operations complete, one arrival on the `mbarrier` at the
same offset as `bar` in every block of the cluster that the `U32` `cta_mask` names. `mask32` picks the `::32b` form over
the `::16b` one. The checker requires a launch that names clusters and a 64-bit `Shared` barrier. Only an NVIDIA emitter
lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. `.sync_restrict::shared::read::mma::a` is not
modelled. Breaking because `Stmt` gains a variant. ROADMAP U95.
