kind: A conformance kernel: an output stage ring in a persistent task loop (ThunderKittens 42)
---
- `tests/kernel_lcsf_ring.rs` runs a persistent task loop whose results pass through a two-stage shared ring with a finalize step, on several block counts, with a control that removes a barrier. Test only.
