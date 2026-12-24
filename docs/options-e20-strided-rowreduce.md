<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: a strided `RowReduce` or `Scan` operand (ROADMAP E20)

Written 2026-11-29 by `unpopped-leaves` at pm-kernels' [TASK] `e20-and-the-rest` (a design note first, then the smallest slice red-first). The row (rockfish via pm-kernels, 2026-11-19): `plan/geometry.rs` requires the streamed input contiguous and unflipped, the output full-width dense, and a `Scan` off the innermost axis every input unbroadcast; strided exists for elementwise and the non-innermost-axis window only. The `Scan` refusal was a panic and is `PlanError::InadmissibleOpInCell` since 2026-11-19.

## What exists (origin/main 0.66.10)

- A plan operand's layout is **abstracted to a structure-key class**, not its strides: `OperandKey { contig: Contiguity, bcast: AxisMask, flipped, .. }`, `Contiguity` = `Contig`, `InnerContig` (last stride 1, outer axes strided), `Strided`, `Broadcast`. `check_row_reduce` and `validate_scan` read that class.
- `RowReduce` addresses every operand **by role and a flat index**: `RowStreamed` `base + j` with `base = row * k` ("assumes a dense last axis"), `ColBroadcast` `j`, `RowScalar` `row` (`rr_role`, the oracle's `role_index`). The strides are never read: the oracle's `read_flat` adds the buffer's base offset to a flat index, and an emitter emits `idx = row*k + j`. That is why `Contig` and not flipped are required: a view with another layout would be read at the wrong address, silently.
- The oracle reduces **sequentially in ascending `j`, in `f64`**, one stage at a time (`eval_row_reduce`); an emitter's order is its own, inside the accuracy band the contract records.
- Consumers of a plan `RowReduce`: files naming `RowReduce` at each repo's origin/main (fetched 2026-11-29): baracuda 8 (the CUDA emitter and its tests), fishstringer 1, bonefish 0, vulkane 0, openclownfish 0, rockfish 0, fuel 0; `unpopped-cpu-c` lowers no plan `RowReduce` ("not lowered"). So the only emitter that reads these layouts is baracuda's, and a layout the gate newly admits is a layout it must spell or decline.
- `PlanError` is `#[non_exhaustive]` (`plan/types.rs`): a new variant is additive; `InadmissibleOpInCell { detail }` already carries every decline here as text.

## Each layout, separately

| Operand layout | Meaning for a `RowReduce` | Order / exactness | Decision |
|---|---|---|---|
| **sliced** (`InnerContig`: last stride 1, row stride `ld` other than `k`; the view `x[:, a:a+k]` of a wider matrix) | the same reduction over `k` elements per row, rows `ld` apart | **unchanged**: ascending `j` over the same logical elements; only the row base moves (`row * ld`) | **build** (smallest slice): needs `ld` |
| **transposed** (`Strided`: the reduced axis has a stride other than 1) | the logical row is `k` elements `cs` apart (a column of a row-major matrix) | **unchanged** logically (the order is the view's), but every load is uncoalesced | **decline by name** for now: slow, and an emitter must take two strides; the same rule extends the slice once `ld` exists |
| **broadcast** (`Broadcast`, stride 0 over rows: every row identical) | already supported as the `ColBroadcast` and `RowScalar` roles for the *other* inputs; for the **streamed input** it means one reduction repeated per row | n/a | **decline by name**: reduce the `[k]` vector once and broadcast the result; admitting it changes no result and costs a role |
| **flipped** (a negative stride) | the view reads backwards | **changes**: an emitter walking memory forward sums in the reverse order, and a `Scan` of a reversed view is a reverse scan | **stays declined** (a different feature: the reduction order is part of the answer) |

For a `Scan` off the innermost axis the same table holds per scanned axis; it is **not** part of the smallest slice. The sliced form of an innermost-axis `Scan` was built afterwards, behind its own opt-in `Backend::strided_scan`, so a backend that spells only the `RowReduce` form is not handed a `Scan` it never lowered.

## The smallest slice (red-first, additive)

1. **An opt-in gate, default off**, as the `total_integer_ops` precedent does for integer `Div`: a `Backend` method `strided_row_reduce(&self) -> bool` defaulting to `false` (a trait method with a default is additive). The plan gate admits an `InnerContig` row-streamed input **only** when the backend says yes, so no existing emitter sees a layout it never spelled; every backend that does not opt in gets `InadmissibleOpInCell` naming the layout, as today.
2. **The oracle reads `row * ld`** for an `InnerContig` row-streamed input (`ld` is the operand's row stride from its descriptor; for `Contig` it is `k`, so the dense path is byte-identical).
3. **Tests, each with a refusal and an accepted control:** the gate refuses `InnerContig` without the opt-in and admits it with; the oracle's sliced result equals the dense result of the copied slice (the same elements in the same order); a `Strided` (transposed), a `Broadcast` and a flipped streamed input stay declined with their reason; the seeded mutants are the opt-in ignored, `ld` taken as `k`, and the slice base dropped.
4. **No emitter change in this repo** (`unpopped-cpu-c` lowers no plan `RowReduce`): the consumer note for baracuda is that opting in obliges it to read the row stride; until it does, nothing changes for it.

## What this does not decide

Whether baracuda wants the slice (it is the only consumer: 8 files), and whether the transposed form should follow with a second stride. Both are the consumer's to ask; this note records what each costs.

— lane: unpopped-leaves
