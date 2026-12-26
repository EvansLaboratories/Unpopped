kind: refactor: smaller oracle elementwise evaluator (U39 slice AN)
---
The oracle elementwise evaluator is split into a run struct (the gather coordinates, the output values, the scatter target and the combining store) and a combine function. Behaviour is unchanged.
