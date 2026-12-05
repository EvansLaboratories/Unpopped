kind: **BREAKING**: `ConstInt` literals carry an `i128`, so every `U64` value is a literal (U1)
---
`ScalarExpr::ConstInt` and `DagNode::ConstInt` hold an `i128`; `ir::konst_int`, `types::check_int_leaf` and the
`Lowering::const_int` seam take one. A `U64` literal may be any value up to `u64::MAX`; a value outside its type's range is
still refused. `unpopped-cpu-c` spells a literal above `i64::MAX` with the `ULL` suffix. An emitter's `const_int` closure
changes its parameter type from `i64` to `i128`.
`unpopped-convert` lifts integer literals up to `u64::MAX` (hex, and decimal with a `u`/`ull` suffix) as `U64`; an unsuffixed or
signed decimal above `i64::MAX` still declines.
