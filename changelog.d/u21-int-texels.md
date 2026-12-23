kind: `tex1Dfetch<T>` of an integer texture lifts (U21)
---
The converter lifts `tex1Dfetch<T>` for `T` of 8, 16 and 32 bits, signed or unsigned, on a texture the caller states holds `T` texels (`with_texture_texels`): an indexed load that returns the texel as it is. A `float` read of an integer texture (a normalised float in the source) and any other integer form decline by name. Verified by `tests/kernel_body_texture_int.rs` (six texel types on the oracle, declines by name).
