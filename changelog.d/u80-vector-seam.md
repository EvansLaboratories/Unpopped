kind: **BREAKING**: an optional native vector seam, `Lowering::vector` (U80)
---
- `Pack`, lane-wise `Add`/`Sub`/`Mul`/`Min`/`Max`/`Fma` and `Extract` reach `Lowering::vector` (`VectorOp`) when an emitter sets it; without it nothing changes except below. Test: `every_native_vector_form_reaches_the_seam_with_the_operands_the_oracle_uses`.
- Without the seam, lane-wise arithmetic on packed integer locals now declines instead of reaching the float `arith`/`binary`/`fma` seams.
- `Lowering::vector_type` names a vector type so a shared packed value is declared once; without it a shared packed value is inlined, no longer declared with the scalar compute type.
