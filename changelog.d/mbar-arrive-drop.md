kind: **BREAKING**: `Stmt::MbarArriveDrop`, `mbarrier.arrive_drop` (CUDA 21)
---
A new `Stmt` variant `MbarArriveDrop { bar }`: an arrival that also lowers the arrival count every later phase of the barrier expects. It is the same release-class atomic access with the same traps as `MbarArrive`, and it counts threads only (no transaction bytes, no copy). The oracle models it; the serial C emitter declines it by name, like the other `mbarrier` statements. NVIDIA only. Verified by a fixture and `tests/kernel_mbar_drop.rs`, whose control (the same sequence with a plain arrival) deadlocks.

— lane: unpopped-leaves
