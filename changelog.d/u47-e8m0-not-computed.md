kind: **BREAKING**: `check_kernel` refuses `F8E8M0` as a compute type and in arithmetic
---
- `F8E8M0` is stored, copied, selected and cast from. Cast it before computing with it. Tests: `kernel_e8m0_storage.rs`.
