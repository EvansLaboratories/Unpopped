kind: **BREAKING**: a float `Select` in a kernel tests its condition at the condition's own type
---
A float `Select` condition is now tested at its own type, as `If` and integer `Select` are, by `unpopped-cpu-c` and the
launch interpreter; earlier `unpopped-cpu-c` versions rounded it to the compute type first: run on the 30 non-yanked
`unpopped-cpu-c` versions with the smallest `F64` subnormal; not run: yanked versions, 0.32.1/0.34.3, `F16`/`F32`-in-half
cases, other values. No project of ours was found that builds such a condition: a text search of 75 repositories, and a
text read of how baracuda, fishstringer and vulkane type a `Select` condition (each uses the plan's compute type);
aliases and macros were not assessed.
Test: `tests/kernel_condition_types.rs`.
