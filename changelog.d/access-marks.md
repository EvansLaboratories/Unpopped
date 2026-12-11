kind: **BREAKING**: `Stmt::MarkedLoad` and `Stmt::MarkedStore`, volatile and coherent accesses for NVIDIA emitters
---
A plain read or write can now carry an `AccessMark`: `Volatile` (CUDA and Triton `volatile`) on a buffer or a `Shared`
element, or `Coherent` (Slang `globallycoherent`) on a buffer. Union rows Slang 11 and the `volatile` part of Triton 9;
cache hints on plain accesses are not here.

- Only an NVIDIA emitter lowers them. The reference interpreter and `unpopped-cpu-c` refuse each by name, so the tests
  pin checker rules and refusals, not values.
- The value of a `MarkedLoad` is treated as thread-divergent.
- Breaking because `Stmt` is exhaustive: every consumer's `match` needs the two arms.
