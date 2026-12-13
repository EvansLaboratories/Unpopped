kind: **BREAKING**: `ElementKind::{I2, U2}`, the KISS `i2` and `u2` tokens (union row CUTLASS 81)
---
`ElementKind` gains two variants, with the `S2`/`U2` storage newtypes (KISS-CLASSIFY-6.1-0023: four per byte, element 0 in
the two low bits). They are lowered where `i4`/`u4` are: a `Load` from a sub-byte buffer, a wrapping `Cast` to or from an
integer, packed lanes, the interpreter and the serial C emitter. No matrix or tile operation takes them. The vendored KISS
dtype manifest and structure-key vectors are re-copied at KISS 870eb2b2. Checked: the emitted C agrees with the interpreter
over every 2-bit field value.
