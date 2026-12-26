kind: refactor: smaller oracle scan evaluator (U39 slice AI)
---
The oracle scan evaluator is split into small named pieces (scan setup, the per-element read and write, and one fold step per operation). Behaviour is unchanged.
