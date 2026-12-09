kind: a descending loop's start is documented as not tied to the row's extent
---
`lift_scan` and `lift_reduction` read a loop's direction, step, start and bound shape, and no more: a descending loop's start name (`k - 1`) and an ascending loop's bound are not compared with the row's extent, which is not known when the loop is lifted. The rustdoc on `consecutive_loop` and the ROADMAP U77 row now say so. No behaviour change.
