kind: refactor: smaller wgmma kernel check (U39 slice BN)
---
The warpgroup matrix-multiply check takes its shape rules, transposes, types, A operand and B tile with fragment as separate functions, called in the original order. Every refusal and its text are unchanged.
