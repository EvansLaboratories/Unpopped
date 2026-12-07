kind: BREAKING: `ScalarExpr::ExternPure`, a pure extern call used as a value (U11)
---
`ScalarExpr` gains the variant `ExternPure { decl, ty, args }`, so every exhaustive match on it must add an arm. `check_module`,
the oracle's module runners and `unpopped-cpu-c`'s `lower_module` hoist it into a `Stmt::ExternCall` on a fresh local
(`Module::hoist_extern_pure`). v1 covers the value of a `Let`, `Assign`, `Store` or `MaskedStore` and an `If` condition; elsewhere,
and outside a module, it is refused.
