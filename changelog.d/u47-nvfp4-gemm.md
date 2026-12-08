kind: an NVFP4 block-scaled GEMM kernel test
---
`tests/kernel_mx_gemm.rs` also runs the NVFP4 form (ROADMAP U47): `F4E2M1` operands, one `F8UE4M3` scale per 16 elements,
compared with a separately written host reference, with a NaN scale code and three mutants that fail by value.
