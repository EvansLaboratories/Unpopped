kind: `KernelFn::fast_math`, the fast-math reading of `f32` arithmetic (CUDA 82)
---
- `KernelFn::fast_math` (`with_fast_math`) reads a function's qualifiable `f32` operations as `ftz`, and `approx` where the operation takes it; a node with its own `Qualified` keeps it. The interpreter runs it; cpu_c declines it by name.
