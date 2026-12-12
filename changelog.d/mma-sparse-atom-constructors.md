kind: `MmaAtom` constructors for the 2:4 sparse `m16n8k16` atoms
---
`MmaAtom::nvidia_m16n8k16_sparse_f16_f32` and `nvidia_m16n8k16_sparse_bf16_f32` build the PTX
`mma.sp::ordered_metadata` atoms (ROADMAP U109), so a consumer no longer spells their fragment layouts itself. The
layouts are the ones Baracuda's device test compares with the dense product on a GPU; a test here checks each lane's
elements against the written rule. Only an NVIDIA emitter lowers them: the interpreter and `unpopped-cpu-c` refuse them
by name.
