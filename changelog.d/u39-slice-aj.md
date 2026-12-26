kind: refactor: smaller oracle window evaluator (U39 slice AJ)
---
The oracle window evaluator is split into a schedule reader, a per-window accumulator and per-tap read helpers. Behaviour is unchanged.
