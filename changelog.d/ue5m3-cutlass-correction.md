kind: docs: CUTLASS does have `UE5M3`
---
Correction to two design notes, which said CUTLASS lacks the `UE5M3` scale type. At CUTLASS `4c307811`, `include/cutlass/float8.h` defines `float_ue5m3_t` (bias 15) and `mma_sm107_desc.hpp` gives it scale format 2; the sm100 descriptor's `ScaleFormat` enum lists only `UE4M3` and `UE8M0`. Docs only.
