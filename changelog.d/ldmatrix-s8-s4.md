kind: **feat**: `ldmatrix` `.s8.s4` through `Stmt::MatrixLoad` (U8b)
---
- **Added:** a `MatrixLoad` from a `Shared` `I4` place is `ldmatrix.m8n16.s8.s4` (`count` 1, 2 or 4; no `trans`): the
  fragment is `4 * count` `I8` elements per lane, sign-extended. Oracle and serial C. No type changes. Not run on hardware.
- Not built: the `.b4x16_p64` and `.b6x16_p32` forms.
