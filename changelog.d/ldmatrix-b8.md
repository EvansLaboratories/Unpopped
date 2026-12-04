kind: **feat**: 8-bit forms of `Stmt::MatrixLoad` and `Stmt::MatrixStore` (U8b)
---
- **Added:** with 8-bit elements `MatrixLoad` is `ldmatrix.m16n16.trans.b8` (`count` 1 or 2) and `MatrixStore` is
  `stmatrix.m16n8.trans.b8` (`count` 1, 2 or 4); `trans` is required. Oracle and serial C. No type changes; kernels with
  16-bit elements are unaffected. The expanded 4-bit and 6-bit forms are not built.
