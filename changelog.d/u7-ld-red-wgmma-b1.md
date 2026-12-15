kind: **BREAKING**: `Stmt::Tcgen05Ld::red` (`tcgen05.ld.red`), `Wgmma` on `B1` operands (U7)
---
`Stmt::Tcgen05Ld` gains `red: Option<Tcgen05Reduce>` (`tcgen05.ld.red.{min,max}{.abs}{.NaN}`): each thread also reduces the values it loaded to one, written to element 0 of a `Private` allocation. `.32x32b` and `.16x32bx2` only; `f32` elements take `.abs` and `.NaN`, `i32` and `u32` take neither. The new field is not defaulted in a struct literal, so a literal of `Tcgen05Ld` must add `red: None` (the stored text is unchanged). `.spcompress` is not modelled.

`Stmt::Wgmma` accepts `ab: B1` (`wgmma.mma_async.m64nNk256.s32.b1.b1` with `.and.popc`): `D = D + popcount(A & B)` over 256 bits per row, an `I32` accumulator, `n` a multiple of 8, row-major `Shared` tiles only (no register `A`, `b_ty`, `satfinite` or layout). The `.xor.popc` form is not modelled.

Both are interpreter and checker only, NVIDIA only; no emitter lowers them and every other target refuses them by name. New tests `kernel_tcgen05_red` (7) and `kernel_wgmma_b1` (4); a seeded mutation of each oracle (the `.NaN` branch, `K` for `B1`) turns them red.
