kind: **BREAKING**: pointer locals, `Stmt::SetPtr` and `Place::Ptr` in the IR, checker and interpreter (U9c)
---
- `LocalDecl::pointer(elem, space)`, `Stmt::SetPtr` with `PtrExpr::{Base, Offset, Select}` over `PtrBase::{Buffer, Alloc}`, and
  `Place::Ptr { local, offset }` for `Load`, `Store`, `MaskedLoad` and `MaskedStore` (`docs/design-u9c-place-ptr.md`).
  No `ScalarExpr` is added: a pointer is never a value, and the space is written, never inferred. A store through a local that can
  be set to a read-only base is refused. The interpreter runs it; every emitter declines it. `Stmt` gains a variant and
  `LocalDecl` a field. Tests: `crates/unpopped/tests/kernel_ptr.rs`.
