kind: refactor
---
Smaller kernel call binding (U39 slice AA): `bind_call` hands the rounding of a float argument and the binding of a group argument to `eval_rounded` and `bind_group`. No behaviour change.
