kind: refactor
---
Smaller kernel check and launch (U39 slice AD): `check_kernel_with` hands its parameter scoping to `declare_params`; the launch `advance` hands the yield requeue and the barrier release to `requeue_yielded` and `release_or_deadlock`. No behaviour change.
