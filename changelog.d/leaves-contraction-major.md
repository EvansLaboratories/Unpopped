kind: A contraction with transposed operand roles evaluates and lifts (CUDA 55)
---
- The plan evaluator and `lift_contraction_opdef` read each operand of a contraction by its `ContractionAxes` roles, so `[K,M]`, `[N,K]` and other role orders give the right product. Before, the plan evaluator assumed `[M,K]` by `[K,N]` positions and the lift declined any other order. No key changes.
