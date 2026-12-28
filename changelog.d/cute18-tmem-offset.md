kind: test: a tensor-memory column address chosen at run time, as a recipe (union row CuTe 18, stays open)
---
`tests/kernel_tmem_offset_recipes.rs`: `Stmt::Tcgen05St` and `Stmt::Tcgen05Ld` at a column computed and chosen while the
kernel runs, with a mutant, and the refusal of a tensor allocation passed to a function, which is what keeps the row open.
No IR change.
