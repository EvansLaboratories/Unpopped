kind: **BREAKING** `Stmt::MarkedMaskedLoad`, a predicated load that carries a cache operator or an L1 eviction priority
---
A new `Stmt` variant: `MarkedMaskedLoad { local, place, mask, fill, mark }`, a `MaskedLoad` of a buffer element with a program-supplied `AccessMark::Cache` or `AccessMark::Evict` (a hint, never a meaning). Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. The mark is a field the program supplies; nothing in the crate computes one. ROADMAP U102 notes the form.
