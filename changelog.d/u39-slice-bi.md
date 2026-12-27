kind: refactor: smaller checker, optimizer, oracle and layout functions (U39 slice BI)
---
Six functions are split into smaller private ones: the cluster store check, the integer operator gate, the k-best
table, the local definition count, the oracle's mbarrier statement and `view_to_layout`. No behaviour change.
