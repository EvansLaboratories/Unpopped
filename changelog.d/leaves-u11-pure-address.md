kind: a pure extern call in an address or a mask
---
`ScalarExpr::ExternPure` (ROADMAP U11) is now hoisted from the addresses, masks, fills and atomic operands of the
memory statements too, not only from values, conditions and `For` bounds, and the effects analysis looks in the same
places. Triton's `pack` needs no field: an asm instance over `N` elements is a declaration with `N` times the
parameters and results.
