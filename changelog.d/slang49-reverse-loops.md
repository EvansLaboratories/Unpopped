kind: `unpopped-autodiff` reverse mode covers `For` with constant bounds (Slang union row 49)
---
`reverse` differentiates a counted loop pass by pass, nested loops and branches inside them included. What each pass keeps, its counter included, goes into `Private` allocations of the produced function, so a kernel with a loop runs under the oracle with a one-thread launch. Bounds that are not integer constants, loops making more than 65536 passes, `While` and early exits are refused (`tests/reverse_matches_forward.rs`).
