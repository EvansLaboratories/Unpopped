kind: **BREAKING**: `Stmt::MatVec` and `Stmt::OuterAccumulate`
---
Two new statements: a per-thread matrix-vector product with an optional bias, and an atomic outer-product accumulate,
over `F32` runs of consecutive elements. The checker and the CPU oracle implement them; `unpopped-cpu-c` refuses them by
name and no emitter lowers them. Covers part of Slang union row 27. `Stmt` is exhaustive, so a consumer that matches it
needs two new arms.
