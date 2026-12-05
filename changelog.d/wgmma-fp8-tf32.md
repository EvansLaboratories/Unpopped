kind: **feat**: 8-bit float and `tf32` inputs for `Stmt::Wgmma`; `tf32` for `Stmt::Tcgen05Mma`
---
- **Added:** `Wgmma { ab: Fp8E4M3FN | Fp8E5M2 }` (PTX `wgmma.mma_async.m64nNk32`, `A` and `B` of one type, `f32`
  accumulator): `K` is 32, shared-memory or register `A` (a 16-value fragment), no MN-major layout. Oracle only; serial C
  still refuses `Wgmma`. Mixed `e4m3`/`e5m2` operands and the `f16` accumulator are not expressible on this statement.
  Patent wording: applies 519 B; wrapper read 2026-11-27; not a clearance; no attorney; findings not advice.
- **Added:** `ab: F32` means `.tf32` on both statements (`K` = 8 per instruction), each operand element rounded to tf32
  (ties away from zero) before its product, `f32` accumulator. No MN-major layout on `Wgmma`. Oracle only; serial C
  still refuses both. US11126428B2 claim 15 reads **needs more** (`docs/PATENT-SWEEP.md`); released by CireSnave's
  2026-12-04 ruling (board 557 A); not a clearance; no attorney; findings not advice.
