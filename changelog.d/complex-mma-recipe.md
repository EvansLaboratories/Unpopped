kind: a complex tile MMA as a recipe over real tiles (test only)
---
ROADMAP U123. `tests/kernel_tile_complex_mma.rs`: four `TileMma` over real and imaginary tiles for `F16` and `BF16`, into
`F32` and half accumulators, checked against a hand formula with a mutant, and the sign flip of the imaginary tile checked on
every sign and exponent of each type. No new statement.
