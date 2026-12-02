kind: additive: `TileMma` multiplies integer tiles into an `S32` accumulator (ROADMAP U74)
---
Tiles may now hold `I32`, `I8`, `U8`, `I4` or `U4` elements, and `Stmt::TileMma` takes `S8`/`U8`/`S4`/`U4` operands (A and
B the same type) with an `I32` C and D: exact integer sums that wrap at 32 bits, the integer `wmma.mma` types of PTX ISA 9.5
section 9.7.16.4.5. `.satfinite` is not modelled. A `TileStore` of a sub-byte tile is refused. The `why` texts of the
element-type and accumulator refusals changed.
`fixtures::fixtures_integer` now also returns `TileLoad`, `TileFill` and `TileStore` (not `TileMma`: it needs 8- or 4-bit
operands). `unpopped-cpu-c` still declines every tile statement. US12314717B2 (8-bit and
4-bit forms): applies 519 B; wrapper read 2026-11-27; not a clearance; no attorney; findings not advice. Tests:
`tests/kernel_tile_int.rs` (red before the change).
