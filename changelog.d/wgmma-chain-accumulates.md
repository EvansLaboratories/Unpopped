kind: the reference interpreter accumulates chained `wgmma` products
---
Several `Stmt::Wgmma` with `scale_d` into one `d` before the `WgmmaWait` accumulate in the reference interpreter, as PTX ISA 9.5 9.7.17.7.1 describes: such products need no fence between them.

A test of the complex warpgroup MMA as a recipe over real and imaginary tiles (`tests/kernel_wgmma_complex.rs`, ROADMAP U123).
