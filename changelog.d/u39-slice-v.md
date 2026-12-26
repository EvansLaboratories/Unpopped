kind: refactor
---
Smaller kernel checks and lifts (U39 slice V): `check_mma_pair` hands its single-block statement to `pair_share` and its alignment rule to `check_pair_n_alignment`; the window lift `taps` hands its loads to `tap_loads`. No behaviour change.
