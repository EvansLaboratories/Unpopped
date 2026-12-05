kind: **BREAKING**: the launch interpreter runs a `Select` on a non-integer condition; a wider-than-compute condition is not rounded away
---
`check_kernel` accepts a `Select` condition of any scalar type but `I4`/`U4`, and the launch interpreter trapped
`Unsupported("comparison of a non-integer operand")` for a non-integer one in an integer `Select` (`Bool`, the float types,
`B1`). It now tests the value `!= 0`. An `If`, `While` or mask over a condition wider than the compute type (`F64`, or `F32`
in an `F16`/`Bf16` kernel) was rounded to the compute type first, so a tiny nonzero value was not taken while
`unpopped-cpu-c`'s C took it; the interpreter now takes it. Its results change for such kernels only. A float `Select` is
unchanged: it and the C both test the condition rounded to the compute type.
Test: `tests/kernel_condition_types.rs`.
