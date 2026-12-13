kind: **BREAKING**: `ScalarExpr::IntOp3`, `lop3`, `prmt`, funnel shift and `cvt.pack` (CUDA 87, 88)
---
- `ScalarExpr::IntOp3(IntOp3, a, b, c)` is a three-operand operation on 32-bit integers: `Lop3(lut)`, `Prmt(PrmtMode)`, `FunnelShift { left, clamp }` and `PackSat { signed, bits }`, each as PTX ISA 9.5 defines it. Kernel bodies only.
- The interpreter runs it. Every emitter here declines it by name; `DeclinedOp::IntOp3` is the new reason.
