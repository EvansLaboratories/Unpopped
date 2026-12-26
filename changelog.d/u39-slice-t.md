kind: refactor
---
Smaller oracle functions (U39 slice T): `int_extreme` reads a table of ranges, and the kernel `store` hands its global-buffer case to `global_store`. No behaviour change.
