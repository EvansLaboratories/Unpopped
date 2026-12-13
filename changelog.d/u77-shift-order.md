kind: a shift evaluates its left operand first
---
`unpopped-convert`: in `i << i++` and `i >> (i = 1)` the left operand is now read before the right one writes it, as C++17 does (`tests/kernel_body_assignment_order.rs`).
