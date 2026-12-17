kind: test: conformance round 23 (mutation pass over the lane shuffles behind the AMD cross-lane permutes, U112)
---
Conformance round 23: the oracle's lane sources for `Shuffle` and `Broadcast` (the statements the U112 permutes are written with). 12 seeded mutants: all killed. One survived the existing tests and is killed by the new `kernel_collective_broadcast_wrap.rs`: a `Broadcast` lane operand reduced by a truncating remainder and an absolute value instead of a Euclidean remainder, which reads another lane for a negative operand (lane `-3` of 32 is lane 29).

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.
