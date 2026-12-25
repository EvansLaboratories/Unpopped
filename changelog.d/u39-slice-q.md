kind: refactor
---
Smaller core functions (U39 slice Q): `cast_bits` hands each of its four cases to a named function, and `packed_node` hands its operation table to `packed_operation`. No behaviour change.
