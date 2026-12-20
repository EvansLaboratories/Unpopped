kind: `cfamily::param_ctype`: a half plan's runtime scalar param is a `float` (D3)
---
A half (`F16` or `Bf16`) plan's runtime scalar param is declared `float`: the caller passes a float value, the plan computes in `float` and encodes once at the store (the U26 contract). Every other dtype is unchanged. `tests/half_scalar_param.rs` checks every 16-bit input pattern for `F16` and `Bf16` against the oracle through a real C compiler.
