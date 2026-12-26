kind: refactor: smaller scan and row-reduce plan checks (U39 slice AR)
---
The scan and row-reduce plan checks are split by what they check (dtype, axis, operand roles, expressions). Every refusal and its text are unchanged.
