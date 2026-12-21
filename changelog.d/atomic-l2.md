kind: **BREAKING** `Stmt::AtomicRmwL2`, an atomic read-modify-write carrying an L2 eviction priority
---
A new `Stmt` variant `AtomicRmwL2 { op, place, value, old, order, scope, l2 }`: an `AtomicRmw` of a buffer element with a program-supplied `L2Eviction`, a hint that changes no value. A form with no old value takes `Relaxed` or `Release`; one with an old value takes `Relaxed`, `Acquire`, `Release` or `AcqRel`. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U102 notes it.
