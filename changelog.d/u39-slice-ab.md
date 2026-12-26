kind: refactor
---
Smaller oracle code (U39 slice AB): `eval_row_sort` hands its output buffers, permutation and per-row write to `sort_outputs`, `sorted_permutation` and `SortSink`; `tcgen05_scales` hands its mask to `scale_used_mask` and builds its word with `ScaleWord::new`. No behaviour change.
