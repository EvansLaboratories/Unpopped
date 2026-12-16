kind: feat: the oracle interprets the swizzled K-major source of `tcgen05.cp` (U61)
---
The unicast `tcgen05.cp` meaning (`.128x256b`, `.128x128b`) now takes a swizzled K-major `Canonical` source (32, 64 and 128 byte), through the same walk and `Swizzle<B,4,3>` XOR as the matrix descriptors of `Wgmma` and `Tcgen05Mma` (design notes 5c, 5m). An MN-major source is refused by name. Verified in `tests/kernel_tcgen05_cp_meaning.rs` against offsets computed independently from the formula, with a control that a swizzle changes the result.
