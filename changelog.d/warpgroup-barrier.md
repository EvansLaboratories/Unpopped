kind: a written `Barrier` of `Warpgroup` scope, for NVIDIA emitters
---
- `check_kernel` admits a `Full` `Barrier` of `Warpgroup` scope in a launch of whole warpgroups (32-lane subgroups, block `[x, 1, 1]`, `x` a multiple of 128). Named barriers, fences and atomics at that scope stay refused.
- Only an NVIDIA emitter lowers it. The reference interpreter and `unpopped-cpu-c` refuse it by name.
- Union row ThunderKittens 12.
