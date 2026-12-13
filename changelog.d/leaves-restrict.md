kind: `KernelFn::restrict_params`, the `restrict` fact on a buffer parameter (CUDA 1)
---
- `KernelFn::restrict_params` (`with_restrict`) declares that a buffer parameter's storage is reached through that parameter only. The interpreter refuses a launch whose pointer array names a listed parameter (`KernelTrap::RestrictAliased`); it does not check accesses. New reasons `KernelError::BadRestrict` and `KernelTrap::RestrictAliased`.
