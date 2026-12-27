kind: refactor: smaller oracle, checker, type and schedule functions (U39 slice BJ)
---
Five functions are split into smaller private ones: the oracle's vector load and `wgmma` hand-over, the packed half of
the operator typing rule, `check_schedule` and the allocation layout check. No behaviour change.
