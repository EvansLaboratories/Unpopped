kind: **BREAKING**: `Stmt::Tcgen05Cp`, `tcgen05.cp` from shared memory into tensor memory (NVIDIA only)
---
New statement `Stmt::Tcgen05Cp` (ROADMAP U86) with `Tcgen05CpShape` (`.128x256b`, `.128x128b`, `.4x256b`,
`.64x128b.warpx2::02_13`, `.64x128b.warpx2::01_23`, `.32x128b.warpx4`: each shape carries the multicast PTX requires of
it, so no other pairing can be written), `Tcgen05CpUnpack` (the 4-bit and 6-bit to 8-bit decompressions) and
`two_block` (`.cta_group::2`). `check_kernel` requires a `Shared` source with a descriptor layout, a tensor destination
with the columns the shape fills, and one `.cta_group` for every `tcgen05` product and copy of a kernel (so a
`Tcgen05Mma` beside a two-block operation is now refused). **Only an NVIDIA emitter lowers it**: the interpreter returns
`KernelTrap::Unsupported` and `unpopped-cpu-c` declines it, both naming the statement. Which source byte lands on which
tensor-memory lane and word is not in the PTX text and is not modelled. Breaking for an exhaustive match on `Stmt`.
Not built: `tcgen05.shift`, `tcgen05.st`.

Sources: PTX ISA 9.5 sections 9.7.18.2.3, 9.7.18.6.2 and 9.7.18.9.
