kind: additive: 1-bit `TileMma`, statement only; lowering held on a patent read (ROADMAP U75)
---
`TileShape` gains `bit_op: Option<BitOp>`, made with `AllocDecl::b1_tile`: `B1` operand tiles whose `TileMma` combines
bits with `and` or `xor` and counts the set bits into an `S32` sum with `C`. Statement only; lowering is held on a patent
read: no emitter spells it, there is no `Popc` statement and no per-field count. A `B1` tile cannot be stored. US10452398B2:
findings, not advice, in `docs/PATENT-SWEEP.md`; the family is unread. The tile patent text on `Stmt::TileLoad` applies.
Tests: `tests/kernel_tile_b1.rs`.
