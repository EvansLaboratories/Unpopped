kind: Added
---
`unpopped-convert` lifts `__hfma` and `__hfma2` on half and bfloat16 values as a fused multiply-add rounded once to nearest even
at the 16-bit type (`Fma` on the 16-bit values).
