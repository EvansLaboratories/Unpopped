kind: feature, a packed FP4 pair as one byte (Triton union row 36)
---
`Bitcast` of a packed pair of `F4E2M1` to `U8` is admitted (lane 0 is the low nibble), so a kernel can store the pair as one
whole byte (`kernel_fp4_pair_store.rs`, all 256 pairs). The sub-byte `Store` refusal is unchanged. The kernel oracle also
evaluates a packed-to-integer `Bitcast` of other lane types, which it declined before as outside its integer subset.
