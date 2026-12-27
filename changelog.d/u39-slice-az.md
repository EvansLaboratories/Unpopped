kind: refactor: smaller multi-output plan check (U39 slice AZ)
---
The multi-output plan check takes its body walk and its per-output operand check as separate functions. Every refusal and its text are unchanged.
