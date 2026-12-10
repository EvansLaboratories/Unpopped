kind: **BREAKING**: `Stmt::MbarExpectTx`, `MbarTestWait` and `MbarInitFence` (U89)
---
Three `mbarrier` statements (ROADMAP U89): `Stmt::MbarExpectTx` adds to the transaction count without arriving,
`Stmt::MbarTestWait` asks whether a phase has completed without blocking and binds a `Bool` local, and
`Stmt::MbarInitFence` publishes initialised barriers to the cluster (it does nothing in the interpreter).
`unpopped-cpu-c` refuses all three. `Stmt` is exhaustive, so a `match` over it needs the new arms.
