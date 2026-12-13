kind: **BREAKING**: `AtomicOp::Max` and `AtomicOp::Min` are admitted on floating-point elements
---
An `AtomicRmw` `Max` or `Min` on an `F16`, `Bf16`, `F32` or `F64` element used to be refused by the checker. It now
checks and runs, with the rule of `BinaryOp::Max`/`Min` on (old, operand): a NaN wins (the old one if both are), and the
old value is kept on a tie, `-0.0` against `+0.0` included. **An emitter that spells `AtomicOp::Max`/`Min` from the op
alone must now look at the element**: a `maxNum`-style native atomic drops a NaN and is not this statement, so write a
compare-and-swap loop or decline. `unpopped-cpu-c` refuses the float forms by name, the CUDA converter declines
`atomicMax`/`atomicMin` on floating-point elements, and the scatter lift still declines a float atomic max or min.
Tests in `crates/unpopped/tests/kernel_atomic_rmw.rs`. Union row Slang 30.
