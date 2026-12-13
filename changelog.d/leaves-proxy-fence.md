kind: **BREAKING**: `Stmt::ClusterProxyFence`, one-directional proxy fences at cluster scope (CuTe 53)
---
- `Stmt::ClusterProxyFence { acquire }` is the `fence.proxy.async::generic` release, or acquire, at cluster scope. It needs a launch with cluster dimensions.
- NVIDIA emitters only: the interpreter and `unpopped-cpu-c` refuse it by name.
