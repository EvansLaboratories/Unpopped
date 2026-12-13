kind: **BREAKING**: `Stmt::MbarInval`, invalidating an `mbarrier`
---
`Stmt::MbarInval` (union row Triton 57, `mbarrier.inval`) invalidates the barrier at a place, so its element can be used
again or re-initialised. The launch interpreter traps a later use, and an invalidation of a barrier that is not
initialised, as `KernelTrap::MbarrierMisuse`. NVIDIA only: `unpopped-cpu-c` refuses it by name. A new `Stmt` variant,
so every exhaustive match must handle it; `fixtures` has one.
