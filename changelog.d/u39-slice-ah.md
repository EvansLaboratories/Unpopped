kind: refactor
---
Smaller key derivation and token checks (U39 slice AH): `derive_unchecked` hands its operand keys and index width to `derive_operand_keys`; `attribute_bad_contraction` hands its scale and precision coordinates to `take_scale_coordinate` and `check_precision_codes`. No behaviour change.
