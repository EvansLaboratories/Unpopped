kind: feat: `__hadd2`, `__hsub2` and `__hmul2` on `__half2` and `__nv_bfloat162` lift as two scalar operations
---
Each lane is widened to f32, operated on, and narrowed back to the 2-byte type, which equals the 2-byte operation's own rounding for `+`, `-` and `*`. The result is two plain lanes; no packed instruction is implied. `__hfma2` and the packed comparisons still decline by name. Additive; no existing lifted kernel changes.
