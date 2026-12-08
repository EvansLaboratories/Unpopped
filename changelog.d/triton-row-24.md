kind: tests for Triton union row 24
---
No IR change. Row 24: the lifted row sort run through permuted views sorts an axis other than last, byte-equal to a hand
sort on every axis of a rank 3 tensor (`kernel_row_sort_other_axis.rs`).
