kind: `surf3Dwrite` lifts (U21)
---
The converter lifts `surf3Dwrite(v, s, x, y, z)` for a rank-3 surface the caller states with `LiftContext::with_surface`: one plain linear store at `[z, y, x / sizeof(texel)]`, `x` written as `i * sizeof(T)`. A boundary-mode argument and a floating-point coordinate decline by name. Verified by `tests/kernel_body_surface_write.rs` on the oracle.
