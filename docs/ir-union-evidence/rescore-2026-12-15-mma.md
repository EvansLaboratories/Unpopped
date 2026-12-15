<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Addendum to `rescore-2026-12-13.md`: the MMA and tensor-memory rows, at `c0ca4f80` (2026-12-15)

Docs only; nothing was run beyond the tests named. The 2026-12-13 file scored these rows at `94af3f1b`; builds since then
(#801, #806, #808, #811, #819) change the "still missing" column of the rows below and no other score in that file.
Evidence is a symbol and a test name found by grep at `c0ca4f80`; "(IR and oracle only)" means no emitter lowers it.

| Survey row (as numbered in `rescore-2026-12-13.md`) | Old "still missing" | Now | Evidence |
|---|---|---|---|
| CUDA 7, Mojo 10, Triton 59, Slang 40: tensor memory / tmem <-> register | other `tcgen05.ld`/`st` shapes; load wait; subslice | shapes and wait built; **subslice still open** | `TmemShape` and `kernel_tcgen05_shapes.rs` (every shape, 16-lane forms #801); `Stmt::Tcgen05WaitLd`/`WaitSt`, `kernel_tcgen05_shapes.rs::a_loaded_cell_is_written_only_after_the_wait` (#806) |
| CuTe 46: TMEM copies | other load/store shapes; load-with-reduce; the source mapping of the shared-to-tensor copy | shapes and load-with-reduce built; load-with-compression built as data (`.spcompress`, no sparse MMA); **source mapping of the shared-to-tensor copy still open** | `Tcgen05Reduce`, `kernel_tcgen05_red.rs::a_float_reduces_to_its_min_or_max` (#808); `Tcgen05Compress`, `kernel_tcgen05_compress.rs::max_keeps_the_two_largest_in_column_order` (#819); IR and oracle only |
| CuTe 33 WGMMA | b1 and sparse inputs | **sparse inputs** | `Wgmma` with `ab: B1`, `kernel_wgmma_b1.rs::the_product_is_the_popcount_of_the_and_of_the_rows` (#808); IR and oracle only; `.and.popc` only, `.xor` held |
| Mojo 27 wgmma | 1-bit and sparse inputs; transposed forms of other than 16-bit elements | **sparse inputs**; transposed 8-bit and tf32 are refused by design (PTX has no `imm-trans` for them), not missing | as above; `kernel_wgmma.rs::the_checker_applies_the_fp8_rules` |
| CUDA 40 wgmma, Slang 17 | sparse | unchanged: **sparse** | held (board 626) |
| CUDA 41 `tcgen05.mma`, Slang 18, Triton 19 | `.sp`; `.ws`; tensor-memory A | unchanged | held (board 626, row 34, `.ws`) |
| CuTe 35 runtime MMA fields | collector op | unchanged | held |
| CUDA 42, CuTe 36, Slang 19, CUTLASS 20 block-scaled MMA | none (Built) | still Built; `K = 256` is not a PTX shape (Table 50) and `mxf8f6f4` at `K = 64` stays refused on a source conflict | `docs/mma-atom-coverage.md` |

Rows not listed keep their 2026-12-13 score. No row moves between Open, Partial and Built from this addendum: each one above
that changed still has a named missing piece.
