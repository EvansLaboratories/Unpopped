kind: **BREAKING**: `Stmt::MaskedSync`, `Stmt::MaskedCollective`, a split cluster barrier and a `Cluster` collective
---
* `Stmt::MaskedSync { members }`: a barrier of the lanes of a subgroup that a `U32` mask names. It may sit under
  thread-dependent control.
* `Stmt::MaskedCollective { kind, value, result, members }`: `Shuffle`, `Reduce`, `Scan` or `Broadcast` over those
  lanes. A labeled, binary or tiled partition is such a mask.
* `BarrierKind::ClusterArrive { relaxed }` and `BarrierKind::ClusterWait`: the cluster barrier split in two, each
  arrive paired with a later wait in the same block of statements.
* `Stmt::Collective` takes `Scope::Cluster` for `Reduce`, `Scan` and `Broadcast`.
* New `KernelError::ParticipantsUnsupported`.

All four are checked, and lowered by an NVIDIA emitter only: the reference interpreter and `unpopped-cpu-c` refuse
each by name.

**Fixed:** a call (or a `sync` extern) that reaches a cross-block synchronization could sit under a branch on
`BlockIdx`, so that some blocks of a cluster or device never arrived. `check_module` now refuses it with
`BarrierDivergent`.
