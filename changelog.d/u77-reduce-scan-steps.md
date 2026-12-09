kind: **BREAKING**: `unpopped-convert` reduce and scan recognisers require a loop over consecutive elements from one end
---
`lift_scan` and `lift_reduction` now require a `for` whose update moves the loop variable by exactly one and that starts at an end of the range: an ascending loop at `0`, a descending loop at `<name> - 1` running down to `0` (`i >= 0` or `0 <= i`). Other loops, `while` included, decline, and so does a reduction whose loop starts at 1 after seeding from `in[0]`. The upper bound of an ascending loop is not checked. Tests: `reduce_scan_loop_steps.rs`.
