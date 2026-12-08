kind: **BREAKING**: `Stmt::WgmmaFence`, mixed and saturating `Wgmma`, `Tcgen05Mma::disable_output_lane`
---
`Stmt::WgmmaFence` (`wgmma.fence`, IR and oracle; serial C refuses). A `Stmt::Wgmma` now needs one before it and after any load or
store of its fragments, or the oracle traps `MissingWgmmaFence`. `Stmt::Wgmma` gains `b_ty` (mixed `s8`/`u8` and `e4m3`/`e5m2`
operands) and `satfinite`; `Stmt::Tcgen05Mma` gains `disable_output_lane`. Verified by oracle tests in
`kernel_wgmma.rs` and `kernel_tcgen05.rs` against references computed in the test.
