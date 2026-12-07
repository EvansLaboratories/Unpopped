kind: `Global` allocations are launch-wide scratch (Triton union row 14)
---
An `AllocDecl` in `MemorySpace::Global` was refused; it is now scratch the program owns (Triton's `global_scratch_alloc`): one
instance per device for a launch, seen by every block, not initialized. `check_kernel` needs a launch for it
(`KernelError::AllocSpace` otherwise) and refuses a raw byte address or an atomic on it. The oracle race-checks it as global memory
and traps a read of an unwritten element (`KernelTrap::UninitializedScratch`, new). The C emitter declines it by name, as before.
Tests: `kernel_global_scratch.rs`.
