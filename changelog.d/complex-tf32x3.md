kind: Tests
---
Conformance kernels, each compared with an independent reference: a complex 3xTF32 GEMM, FP8 activations in the
mixed-input GEMM, an MX block-scaled GEMM with E8M0 scales, one kernel run under several cluster shapes, a vectorised GEMM under its alignment rule, and SIMD lane
shuffles and reductions.
