kind: feat: autodiff through product scans, sorts, user combines, broadcasts and shuffles (U54)
---
`unpopped_autodiff::forward` differentiates product scans and a `Block` sort, and keeps collectives with an integer
result; `forward_module` differentiates `ReduceWith` and `ScanWith` over a `Block`. `reverse` differentiates a
`Broadcast` and a `Block` `Shuffle` whose lane operand is a `U32` that reads no local.
