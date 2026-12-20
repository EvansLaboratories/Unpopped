kind: converter lifts layered texture reads
---
`unpopped-convert` lifts `tex1DLayered<float>(t, x, layer)` and `tex2DLayered<float>(t, x, y, layer)` onto `Stmt::Sample` with `layer`, for a texture the caller states through the new `LiftContext::with_layered_texture` (the buffer's first dimension is the layer; the layer is clamped and never filtered). A layered form on a texture not stated layered, and a plain form on one that is, decline by name. Verified by `tests/kernel_body_texture_layered.rs` against a reference written without the oracle. `TextureSpec` gains a `layered` field.
