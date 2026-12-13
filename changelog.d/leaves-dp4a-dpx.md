kind: **BREAKING**: `IntOp3::Dp4a` and `IntOp3::Dpx` (CUDA 88)
---
- `IntOp3::Dp4a` is `dp4a`, a four-byte dot product with accumulate. `IntOp3::Dpx(DpxOp, DpxType)` is the integer three-operand maximum and minimum of CUDA's DPX intrinsics, with the `relu` and two-halves forms. The interpreter runs them; cpu_c declines them by name.
