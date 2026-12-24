kind: **BREAKING**: `CoordInt` and `ConstInt` leaves at `I8`, `I16`, `U8` and `U16`
---
`check_int_leaf` now admits the four narrow integer types as a `CoordInt` or `ConstInt` leaf type (ROADMAP U1, small-int leaves), each with its own
literal range (`ConstInt(128, I8)` and `ConstInt(-1, U8)` stay `IllegalIntLeaf`). Arithmetic over them wraps at the type's width. An emitter's
`const_int` and `coord_int` seams can now receive these types: spell them or decline. `unpopped-cpu-c` spells them, and its compile-and-run
differential (`integer_index_arithmetic_wraps_like_the_oracle_in_a_real_compiler`) now covers `I8`, `U8`, `I16` and `U16` against the oracle.
