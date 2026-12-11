kind: feat!: the 2:4 sparse matrix multiply is lowered by NVIDIA emitters only (U100)
---
* **Breaking:** a `Stmt::Mma` over an atom made with `MmaAtom::with_sparse_24` is no longer run by the interpreter or
  lowered by `unpopped-cpu-c`; both refuse it by name (`KernelTrap::Unsupported` and a `LowerError`). The checker still
  admits it, and only an NVIDIA emitter lowers it. Dense and block-scaled atoms are unchanged.
