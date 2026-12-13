kind: **BREAKING**: `IntOp3::Bfe`, `Bfi` and `MadHi`, bit fields and the high product (CuTe 61)
---
- `IntOp3::Bfe { signed }` is `bfe`, `IntOp3::Bfi` is `bfi.b32` with the start and length packed in `c`, and `IntOp3::MadHi { signed }` is `mad.hi` (`mul.hi` with `c = 0`), all on 32-bit words. The interpreter runs them; cpu_c declines them by name.
