kind: a binary partition of a warp as a recipe over the ballot and the masked collective
---
`docs/design-cg-partitions.md` states how a tiled, binary or labeled partition of a warp is written with the statements that exist (`Ballot`, `MatchAny`, `MaskedCollective`, `MaskedSync`), and `tests/kernel_partition_recipes.rs` checks the binary form (it passes `check_kernel`; the interpreter refuses the masked reduction by name). No statement, field or variant is added.
