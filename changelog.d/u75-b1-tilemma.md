kind: feat: b1 `TileMma` lowering via the `.b1` atom and scalar-word popc (U75)
---
`TileMma` on `b1` operands now lowers through the `mma.sync` `.b1` atom (`.and.popc` and `.xor.popc`), the wgmma `.b1` atom, and the scalar-word popcount sum per C element (`mma_b1::b1_tile_atom`, `b1_word_popc_dot`). Forms the ISA does not name stay refused by name. Verified by the oracle against the bit-serial sum (`mma_b1` unit test, `tests/kernel_tile_b1.rs`).
