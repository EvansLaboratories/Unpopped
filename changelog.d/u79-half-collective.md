kind: `F16` and `Bf16` values in `Stmt::Collective` (U79)
---
`check_kernel` admits `F16` and `Bf16` values in `Stmt::Collective` for reduce, scan, shuffle, broadcast and the combine-function forms, and the oracle rounds each fold step to the value type. Vote and `MatchAny` refuse them, `CollectiveTuple` is unchanged, and `unpopped-cpu-c` declines a half collective by name. No barrier semantics change.
