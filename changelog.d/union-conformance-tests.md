kind: Tests
---
Conformance kernels for random-word to float conversions, complex f64 GEMM, blockwise-scaled GEMM over Fp8E4M3FN operands, and GEMM epilogues (amax with FP8 output scale, layer normalisation, dropout), and a GEMM generated from a stated tile hierarchy and stage count, and an epilogue under a stated epilogue tiling in both store modes, and an NVFP4 GEMM chaining the block-scaled atom over two k steps, and a GEMM split over three devices, cooperative and ping-pong warp schedules, swizzled block rasterization, and an interpreter kernel.
