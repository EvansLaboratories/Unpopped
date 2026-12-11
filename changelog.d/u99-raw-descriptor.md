kind: feat: Stmt::MmaRawDescriptor, a multiply given its descriptor words (U99)
---
* `Stmt::MmaRawDescriptor { op, a_desc, b_desc }`: a `Wgmma` or `Tcgen05Mma` whose operand descriptor words are `U64`
  expressions the kernel computes. The wrapped statement still names the memory it reads and keeps every rule of its own.
  Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name.
