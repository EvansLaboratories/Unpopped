kind: converter lifts three-dimensional texture reads
---
`unpopped-convert` lifts `tex3D<float>(t, x, y, z)` for a texture the caller states with three dimensions (`LiftContext::with_texture`, rank 3): `Stmt::Sample` over a rank-3 buffer, `x` the last dimension, nearest or linear, clamp only. A layered three-dimensional texture declines by name. Verified by `tests/kernel_body_texture_3d.rs` (reads of a volume whose texel values name their positions).
