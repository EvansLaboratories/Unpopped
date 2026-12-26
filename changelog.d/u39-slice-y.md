kind: refactor
---
Smaller kernel checks (U39 slice Y): `check_async` hands its size, hint and destination checks to `check_async_size` and `check_shared_dst`; `check_matrix` hands its per-lane element count and fragment checks to `elements_per_lane` and `check_fragment`. No behaviour change.
