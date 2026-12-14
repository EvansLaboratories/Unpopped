kind: `fmaf` and `fma` calls
---
`unpopped-convert`: `fmaf(a, b, c)` and `fma(a, b, c)` lift to the IR's fused multiply-add. Expected values are MSVC's (`tests/kernel_body_fma_calls.rs`).
