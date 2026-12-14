kind: structured BLAS3, fused convolution and half-by-scaled-fp8 kernels (tests)
---
Union rows CUTLASS 15, CUTLASS 51 and Triton 18, as kernel-layer tests with separate references and mutants that fail by
value: a product with a triangular, symmetric or Hermitian operand of which only the lower triangle is stored
(`kernel_blas3_structured.rs`); a convolution with a per-channel scale, bias and ReLU in the same kernel
(`kernel_conv_fused_epilogue.rs`); and an `F16`/`Bf16` operand times a block-scaled `E4M3FN`/`E5M2` operand
(`kernel_dot_scaled_half.rs`). No library change; the plan-layer forms are not built.
