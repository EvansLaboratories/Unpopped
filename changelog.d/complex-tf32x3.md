kind: Tests
---
Conformance kernels, each compared with an independent reference: a complex 3xTF32 GEMM, FP8 activations in the
mixed-input GEMM, an MX block-scaled GEMM with E8M0 scales, one kernel run under several cluster shapes, a vectorised GEMM under its alignment rule, and SIMD lane
shuffles and reductions.

Affected versions of the two layout fixes released in 0.77.4: both the `CopyAsync` fix and the `CopyBulk` / `CopyUnpack`
fix concern copies into an allocation that carries a layout, in 0.62.0 through 0.77.2. Both were reproduced at 0.62.0.
