kind: union rows CuTe 17, CuTe 20 and Mojo 38 closed by tests; the NVFP4 GEMM recipe applies a per-tensor scale
---
Tests and docs only. `kernel_tile_value.rs` gains the pipeline stage loop and a mutant for the owning tile; `kernel_mx_gemm.rs` applies one `F32` scale per tensor under NVFP4, with a mutant that drops it. Each test passes and its mutant gives a different result.
