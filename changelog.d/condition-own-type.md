kind: **BREAKING**: the launch interpreter tests every kernel condition and vote predicate at its own type
---
A float condition (`If`, `While`, `Select`, masks, pointer `Select`, `Assume`) and a vote predicate are tested at their own type,
whatever the kernel compute type, so a branch can take a different arm than in earlier versions.
Tests: `crates/unpopped-cpu-c/tests/kernel_condition_types_emit_agrees.rs` (interpreter value and agreement with the emitted C).
