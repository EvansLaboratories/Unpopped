kind: refactor: smaller oracle contraction evaluator (U39 slice AL)
---
The oracle contraction evaluator is split into a run struct with one method per step (the K-sum pair, the integer source-C add, the epilogue). Behaviour is unchanged for plans the gate admits.
