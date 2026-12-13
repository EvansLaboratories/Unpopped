kind: `KernelFn::no_inline`, the `__noinline__` hint (CUDA 77)
---
- `KernelFn::no_inline` (`with_no_inline`) records that a function asks not to be inlined. It changes no result, and a target may ignore it.
