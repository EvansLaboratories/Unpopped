kind: **BREAKING**: `Stmt::Tcgen05MmaPair`, the `tcgen05.mma` run jointly by two blocks (NVIDIA only)
---
New statement `Stmt::Tcgen05MmaPair` (ROADMAP U85): `tcgen05.mma.cta_group::2`, one `m x n` product (`m` 128 or 256, `n` a
multiple of 16 up to 256; of 32 for 8-bit integers and for a transposed 8-bit `B`) run by the two blocks of a pair in a
cluster, each holding `m / 2` rows of `A`, `n / 2` columns of `B` and `m / 2` rows of `D`. Dense `.kind::f16`, `tf32`,
`f8f6f4` and `i8`. `check_kernel` requires clusters of an even number of blocks and no `Stmt::Tcgen05Mma` in the same
kernel (every `tcgen05` instruction of a kernel takes the same `.cta_group`, so an emitter spells that kernel's alloc,
dealloc, relinquish and commit with `::2` too). **Only an NVIDIA emitter lowers it**: the interpreter returns
`KernelTrap::Unsupported` and `unpopped-cpu-c` declines it, both naming the statement. It is a new variant and not a flag
on `Tcgen05Mma`, so an emitter that matches `Tcgen05Mma { .. }` cannot spell the one-block instruction for it by mistake.
Breaking for an exhaustive match on `Stmt`. Not modelled: sparse and `.ws` forms, block scaling, the eight-word
`disable-output-lane` vector, tensor-memory `A`, `K = 64`.

Sources: PTX ISA 9.5 sections 9.7.18.5 and 9.7.18.10, Tables 50, 57 and 65; the per-block split of `A` and `B` is from
CUTLASS `mma_traits_sm100.hpp` at `5c179edeb3e2` (BSD-3-Clause, facts only), one source.
