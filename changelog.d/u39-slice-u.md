kind: refactor
---
Smaller kernel oracle (U39 slice U): `exec_atomic` hands its read-modify-write and weak compare-and-swap cases to `exec_atomic_rmw`, `exec_cas_weak` and `finish_weak_cas`. No behaviour change.
