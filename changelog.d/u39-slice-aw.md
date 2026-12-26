kind: refactor: smaller atomic statement check (U39 slice AW)
---
The atomic statement check takes one small function per atomic form (read-modify-write, L2 read-modify-write, weak compare-and-swap). Every refusal and its text are unchanged.
