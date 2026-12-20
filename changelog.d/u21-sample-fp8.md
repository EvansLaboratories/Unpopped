kind: `Stmt::Sample` reads FP8 texels
---
`check_kernel` accepts `Fp8E4M3FN` and `Fp8E5M2` texel buffers for `Stmt::Sample` (each widens to `F32` exactly, so the filter weights act on the texel's own value); the oracle reads them with its ordinary load. `tests/kernel_sample_fp8.rs` checks nearest and linear reads of both formats, and that `I32` texels stay refused.
