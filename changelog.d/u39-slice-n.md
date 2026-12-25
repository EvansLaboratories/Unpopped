kind: refactor
---
Smaller key-derivation functions in `unpopped-vocab` (U39 slice N): `contraction_from_axes` and `derive_contraction` hand their checks to named helpers (`distinct_role_axes`, `role_extent`, `contracted_extent`, `designated_operands`, `spellable_orders`, `reject_reserved_dtypes`, `weight_block`, `derive_plain_contraction`, `derive_batched_contraction`). No behaviour change; every token is byte-identical.
