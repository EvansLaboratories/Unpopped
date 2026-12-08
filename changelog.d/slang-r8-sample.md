kind: **BREAKING**: `Stmt::Sample`
---
A new statement: a nearest or linear read of an `F32` `Read` buffer of rank 1 or 2 at `F32` coordinates, clamped or
wrapped. The checker and the CPU oracle implement it; `unpopped-cpu-c` refuses it by name. Covers part of Slang union
row 8. `Stmt` is exhaustive, so a consumer that matches it needs a new arm.
