kind: refactor: smaller window and row-sort plan checks (U39 slice AQ)
---
The window and row-sort plan checks are split by what they check (dtype, geometry, operand roles, expressions). Every refusal and its text are unchanged.
