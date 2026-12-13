kind: `AtomicOp::AddFtz`, the flush-to-zero `f32` atomic add
---
- `AtomicOp::AddFtz` is `atom.add.f32` without `.noftz`: subnormal inputs and results are same-signed zeros, on an `F32` buffer element. The interpreter runs it; cpu_c declines it by name.
