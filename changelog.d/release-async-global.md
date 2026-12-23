kind: **BREAKING** `Stmt::ReleaseAsyncGlobal`, an asynchronous release store or add to a global buffer element
---
A new `Stmt` variant `ReleaseAsyncGlobal { kind, place, value, scope }` with `ReleaseAsyncKind::{Store, Add}`: a store of one, two or four values, or an add of one value, to a global buffer element with release ordering at `Device` or `System` scope. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U92 notes the forms that are not modelled.
