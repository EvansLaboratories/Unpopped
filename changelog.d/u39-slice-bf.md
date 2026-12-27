kind: refactor: smaller collective kernel check (U39 slice BF)
---
The collective check hands its scope check and its value check to named functions. The result-type match stays whole, and every refusal and its text is unchanged.
