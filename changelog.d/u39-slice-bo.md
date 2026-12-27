kind: refactor: smaller tcgen05 matrix-multiply oracle (U39 slice BO)
---
The oracle step for the tcgen05 matrix multiply takes its runnable check, destination columns, operand tiles, block scales, per-cell product and K choice as separate functions, run in the original order. Results and traps are unchanged.
