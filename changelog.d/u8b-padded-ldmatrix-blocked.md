kind: padded ldmatrix forms recorded as blocked (docs only)
---
ROADMAP U8b and `docs/options-u8-copy-atoms.md`: `ldmatrix` `.b4x16_p64` and `.b6x16_p32` are marked blocked. The source side is stated (PTX ISA 9.5 5.5); where an element sits in the 8-bit result is not stated for `ldmatrix`, and there is no raw 6-bit `ElementKind`. Unblocks on a stated source or a measured run on hardware that executes these forms. No code change.
