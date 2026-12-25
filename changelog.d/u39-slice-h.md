kind: refactor: smaller C-family walker functions (U39 slice H)
---
`unpopped-convert`: `new_field` hands the array-field form to `new_array_field`, `lift_reduce_store` hands the Sum-or-Mean decision to `op_with_divisor`, and `constant_trips` takes one `Trip` value instead of five loose ones. No behaviour change: the `unpopped-convert` tests pass and clippy is clean.
