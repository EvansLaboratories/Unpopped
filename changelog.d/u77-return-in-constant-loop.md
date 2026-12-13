kind: a constant loop that returns from a called function lifts
---
`unpopped-convert`: a `return` inside a constant `for` of a called function failed `check_kernel`, because the loop was unrolled. Such a loop now lifts as a loop (`tests/kernel_body_constant_loop_exits.rs`).
