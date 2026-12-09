kind: **BREAKING**: `unpopped-convert` reduce and scan recognisers require a loop stepping by one
---
`lift_scan` read a descending loop spelled `i = i - 1` or `i += -1` as a forward scan, accepted a strided loop (as did `lift_reduction`), and accepted `i - 1 >= 0` as counting down to zero. Both now require a `for` whose update moves the loop variable by exactly one, and a reverse scan's condition must be `i >= 0` or `0 <= i`; other loops, `while` included, decline. Tests: `reduce_scan_loop_steps.rs` (all four failed before the change).
