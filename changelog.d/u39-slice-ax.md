kind: refactor: smaller output-dtype plan check (U39 slice AX)
---
The output-dtype plan check hands its elementwise and reduction cases to small named functions. The match over the access kinds stays whole, and every refusal and its text is unchanged.
