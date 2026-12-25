kind: refactor
---
Smaller C-family walker functions (U39 slice K): `counted_for` hands its bound checks to `counted_limit`, and `constant_trips` hands its refusal to `endless_loop`. No behaviour change.
