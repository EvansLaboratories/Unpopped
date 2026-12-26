kind: refactor
---
Smaller mixed-type evaluation (U39 slice AE): `eval_mixed` hands its packed-lane case, its operand evaluation and its per-operation rounding to `extract_lane`, `eval_scalar_operands` and `round_node`. No behaviour change.
