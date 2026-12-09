kind: **BREAKING**: `unpopped-convert` reduce and scan recognisers require an ascending loop to run to a single-operand bound
---
`lift_scan` and `lift_reduction` now lift an ascending loop only when its condition is `i < bound` or `bound > i` with `bound` one operand (a name, a literal, a member or a call, parenthesised or not). A loop such as `i < k - 1`, `i <= k`, `i < k / 2` or `i != k` declines. Tests: `reduce_scan_loop_steps.rs`.
