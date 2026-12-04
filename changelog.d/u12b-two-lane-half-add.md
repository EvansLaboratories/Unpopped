kind: two-lane `F16`/`Bf16` atomic `Add` (U12b); a vector access of a laid-out allocation traps
---
A `Stmt::AtomicRmw` `Add` takes a two-lane packed value of `F16` or `Bf16` (PTX `atom.add.f16x2`, `.bf16x2`) on a buffer
element or a `Shared` allocation element: the place names the first of the pair, which must be at an even index
(`UnalignedVectorAccess` otherwise), each lane is added and rounded on its own, and `old` is the pair held before. Other
ops, the multicast place and `unpopped-cpu-c` do not take the pair (the checker or the emitter refuses).
In the launch interpreter a vector access of a laid-out allocation traps `Unsupported`. No patent search or read was done
for the two-lane atomic.
