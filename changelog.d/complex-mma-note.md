kind: docs: a design note for the ThunderKittens complex MMA (proposal, no code)
---
`docs/design-complex-mma.md` records the source (ThunderKittens, commit c581269a, MIT) a complex MMA follows (four real MMAs into two accumulators, one rounding per MMA), a recipe over existing `TileMma` statements that reproduces it (an exact sign flip of the imaginary `A` tile, then four MMAs), and the questions that need a ruling. Docs only.
