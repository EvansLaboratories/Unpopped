kind: the interpreter runs an integer operator under a `Cast` or `Bitcast`
---
- The kernel interpreter no longer panics ("ill-typed Bitcast operand") on a checked kernel that puts an integer bitwise,
  shift or division operator directly under a `Cast`, `Bitcast` or `BitcastPacked`.
