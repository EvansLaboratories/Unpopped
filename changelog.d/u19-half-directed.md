kind: Added: the converter lifts the directed `half` and `bfloat16` conversions (`__float2half_rz/_rd/_ru`, `__float2bfloat16_rz/_rd/_ru`)
---
`unpopped-convert` now reads the six names into a `Cast` with that rounding (`RoundMode::TowardZero`, `TowardNegInf`, `TowardPosInf`); before, only the unnamed and `_rn` forms were read. The interpreter runs them (`tests/kernel_body_half_conversions.rs` pins both signs and overflow). `unpopped-cpu-c` still declines a directed-rounding narrowing by name.
