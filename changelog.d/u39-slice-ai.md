---
kind: refactor
---
The oracle's scan evaluator is split into small named pieces (scan setup, the per-element read and write, and one fold step per operation). Behaviour is unchanged.
