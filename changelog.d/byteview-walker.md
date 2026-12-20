kind: a `T*` view of a byte region stored in a pointer array lifts as `PtrExpr::ByteView`
---
The C-family lifter turns `T* s[2]; s[0] = (T*)sp;` over a `U8` or `I8` allocation or buffer into `PtrExpr::ByteView` at the byte offset as written, where it declined by name before. Nothing rounds or masks the offset: one that is not a whole `T` traps when the view is set. A base of another element type still declines by name. `tests/kernel_body_pointer_carve.rs` runs the carve-up on the oracle, with a misaligned step and a base that is not bytes beside it.
