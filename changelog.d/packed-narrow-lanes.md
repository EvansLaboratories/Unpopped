kind: `unpopped-cpu-c` spells packed `F16`/`Bf16` locals; a lane of a `Pack` evaluates at any dtype
---
`unpopped-cpu-c` now spells a packed local with `F16` or `Bf16` lanes: lane-wise arithmetic, `Extract`, and the vector
`Load`/`Store` (ROADMAP U15, slice 2). Sub-byte lanes are still declined. The two-lane multicast
`Add` is still declined, now because a packed local is not spelled in a launch that reaches a peer. Two defects found building it are fixed:
the launch interpreter trapped `Unsupported` on a lane of a `Pack` whose lanes are not read at the compute dtype, and
the cpu-c C of such a lane of narrow floats computed on the bit patterns as integers. Not covered: a lane-wise operator
over two NaNs of different payloads (which one a C addition keeps is the compiler's choice). No patent search or read
was done for it.
Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`, `tests/kernel_packed.rs`.
