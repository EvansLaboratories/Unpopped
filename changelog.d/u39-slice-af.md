kind: refactor
---
Smaller oracle and lift code (U39 slice AF): the tile product `tile_mma` computes each element through `mma_cell` over an `MmaProduct`, with `mma_mode` reading its mode; the expression `tokenize` hands numbers and punctuation to `number` and `punctuation`. No behaviour change.
