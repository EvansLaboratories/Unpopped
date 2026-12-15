kind: **BREAKING**: `Stmt::PtrCompare`, pointer comparison
---
A new statement `Stmt::PtrCompare { local, op, lhs, rhs }` (`PtrCompareOp::{Eq, Lt}`) declares a `Bool` local from two pointer locals of one element type: pointers into one memory compare by element offset, `==` of two different memories is false, and `<` of two different memories traps in the interpreter. The checker takes it in the entry function only; `unpopped-cpu-c` declines it by name. Verified by `tests/kernel_ptr_compare.rs` (a mutant turning `<` into `<=` is caught).
