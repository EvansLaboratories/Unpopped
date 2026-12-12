kind: docs: affected versions of two fixes released in 0.88.0
---
Affected versions of two things fixed in 0.88.0. The first published release with the fixes is 0.90.2.

- `unpopped`, `contract::ulp_bound` and `ulp_bound_measured_for`: a finite bound was reported for an approximate cosine (`Qualified(Cos)` with `approx` set), where it is now reported as unknown. Do not rely on that figure. Affected: 0.68.0 to 0.87.0.
- `unpopped-convert`: a `cp.async` byte count or `cp.async.wait_group` count written with a leading 0 (octal in C) was read as decimal; it now declines by name. Affected: 0.56.12 to 0.87.0.
