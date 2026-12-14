kind: a GEMM epilogue that writes scale factors (test)
---
Union row CUTLASS 23: `kernel_gemm_sfd.rs` is a kernel-layer GEMM whose epilogue stores each vector of four outputs as
`Fp8E4M3FN` together with one `E8M0` scale, and checks both against a separate reference; an amax without `abs` and one scale
per row fail by value. No library change. The plan-layer output role is not built.
