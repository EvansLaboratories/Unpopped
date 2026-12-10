kind: **BREAKING**: `Stmt::ReadCounter`, hardware counter reads, for NVIDIA emitters
---
- `Stmt::ReadCounter { counter, result }` with `HardwareCounter::{SmId, Clock, GlobalTimer}` (`U32`, `U64`, `U64`). A new `Stmt` variant, so an exhaustive match needs an arm.
- The result is treated as thread-dependent by the uniformity rules.
- Only an NVIDIA emitter lowers it. The reference interpreter and `unpopped-cpu-c` refuse it by name.
- Union rows: the register reads of CUDA 90, CuTe 28, Mojo 2 and ThunderKittens 44.
