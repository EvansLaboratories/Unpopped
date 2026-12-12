kind: **BREAKING**: `Stmt::StorePtr` and `Stmt::PtrToInt`: pointer arrays and pointer/integer conversion
---
Pointers built inside a kernel (ROADMAP U104, `docs/design-u9c-place-ptr.md` section 13).

- `LocalDecl::pointer_array(elem, space, len)`: a per-thread array of pointers. `Stmt::StorePtr` writes an element and `PtrExpr::Element` reads one.
- `Stmt::PtrToInt` declares a `U64` address; `PtrExpr::FromInt` converts an integer back, in the space the destination declares. Both are for the entry function only.
- The checker, the interpreter and `unpopped-cpu-c` run them. An unstored element, an index out of the array, an integer that names no memory the thread can reach, an address that splits an element and an access the memory behind it does not allow all trap.
- `Stmt` is matched exhaustively, so an emitter that does not lower them must decline them by name.
- Not included: a pointer array in `Shared` memory, and the source walker.
