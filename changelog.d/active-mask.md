kind: **BREAKING**: `Stmt::ActiveMask`, the mask of the active lanes
---
`Stmt::ActiveMask { result }` declares a `U32` mask of the warp lanes active where it stands (CUDA `__activemask()`). It
is legal under divergent control. Only an NVIDIA emitter lowers it; the reference interpreter and `unpopped-cpu-c` refuse
it by name. A match over `Stmt` needs the new arm.
