kind: **BREAKING**: `Stmt::Tcgen05MmaPair` takes a `disable_output_lane` vector
---
`Stmt::Tcgen05MmaPair` has a new field, `disable_output_lane: [u32; 8]`, the `disable-output-lane` vector of `.cta_group::2` (PTX ISA 9.5 9.7.18.10). All zero is the default and writes every lane; serialized kernels without the field still read. Code that builds the variant must name it. As the statement itself, it is checked and never interpreted: only an NVIDIA emitter lowers it. A mask that is not all zero is refused with `block_scale` and in a kernel that holds a `tcgen05.shift`.

**Breaking:** the checker refuses a `disable_output_lane` mask that is not all zero on a block-scaled `Stmt::Tcgen05Mma`: the block-scaled syntax of `tcgen05.mma` has no such operand.
