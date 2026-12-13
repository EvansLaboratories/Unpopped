kind: `Shuffle` and `Broadcast` at `Warpgroup` scope (ThunderKittens 12)
---
- A `Collective` of `Shuffle` or `Broadcast` may name `Scope::Warpgroup` in a launch of whole warpgroups; lanes are numbered over the 128 threads. The interpreter runs it; cpu_c declines it by name.
