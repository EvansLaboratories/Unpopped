kind: refactor: smaller tcgen05 matrix check (U39 slice BM)
---
The tcgen05 matrix-multiply check takes its integer form, its 4-bit layout, its accumulator, its tiles, its geometry and its block-scale part as separate functions, called in the same order. Every refusal and its text are unchanged.
