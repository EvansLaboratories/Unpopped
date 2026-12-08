kind: tests for two union rows built from existing nodes
---
`tests/kernel_union_math.rs` runs on the oracle: `saturate`, `lerp`, `modf` and `frexp` (Slang 40), and `modf`, `frexp`
and `sincos` as two results of one operand (Slang 41). No library change.
