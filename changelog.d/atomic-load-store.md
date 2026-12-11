kind: **BREAKING**: `Stmt::AtomicLoad` and `Stmt::AtomicStore`, ordered atomic accesses for NVIDIA emitters
---
An atomic read or write of one element with a `MemoryOrder` and a scope, on a buffer or a `Shared` element of an
integer, `F32` or `F64` type. A load takes `Relaxed`, `Acquire` or `SeqCst`; a store `Relaxed`, `Release` or `SeqCst`.
Union rows Slang 29 and Triton 29, the load and store parts.

- Only an NVIDIA emitter lowers them. The reference interpreter and `unpopped-cpu-c` refuse each by name, so the tests
  pin checker rules and refusals, not values.
- The value of an `AtomicLoad` is treated as thread-divergent.
- Breaking because `Stmt` is exhaustive: every consumer's `match` needs the two arms.
