kind: refactor: smaller oracle fidelity comparison (U39 slice BJ)
---
The oracle fidelity comparison takes one small function per comparison kind (bit-exact, integer, complex, float). The match over the fidelity stays whole, and every message and result is unchanged.
