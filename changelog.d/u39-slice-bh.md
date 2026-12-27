kind: refactor: smaller cast legality check (U39 slice BH)
---
The cast legality check hands the clamp-finite-only targets and the endpoint-kind saturation rule to named functions. Every refusal and its text are unchanged.
