kind: tests for four union rows built from existing nodes
---
`tests/kernel_union_idioms.rs` runs on the oracle: two `F16` lanes packed into a `U32` (Slang 33), count-trailing-zeros
and bitfield extract and insert (Slang 38), a block view advanced as `Place` arithmetic in row and column order
(Triton 10), and uniform and Box-Muller normal floats from random words (Triton 39). No library change.
