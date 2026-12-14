kind: half bit casts and two-byte memcpy
---
`unpopped-convert`: `__ushort_as_half`, `__half_as_ushort` and the `short` and `bfloat16` forms lift, and `memcpy` into a two-byte scalar lifts (`tests/kernel_body_half_bits.rs`).
