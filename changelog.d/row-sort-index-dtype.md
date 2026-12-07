kind: oracle row-sort index output is I32; newer serde_json
---
The plan oracle tagged and sized the index output of `SortOut::Both` with the value dtype while writing `I32`
positions into it. It is now an `I32` buffer of four bytes per element. `serde_json` is now at least 1.0.157.

Also unrecorded in the `0.75.9` entry: the walker lifts `enum` and `enum class`, and an atomic or `atomicCAS` through a
pointer into a buffer (a `Place::Raw` atomic, also in `check_kernel` and the oracle); the `f32` constants of
`__expf`, `__exp10f`, `__logf` and `__log10f` no longer decline in a `double` kernel.
