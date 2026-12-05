kind: `unpopped-cpu-c` spells the two-lane `F16`/`Bf16` atomic `Add`, multicast included
---
`unpopped-cpu-c` now spells an `AtomicRmw` `Add` of a two-lane `F16` or `Bf16` value on a buffer or `Shared` pair, with
its old value, and its multicast form (ROADMAP U12b). Each lane is rounded once; a pair not aligned to two elements or
past the buffer returns the status the launch interpreter's trap maps to. No patent search or read was done for it.
Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`, `tests/kernel_multicast_emit_agrees.rs`.
