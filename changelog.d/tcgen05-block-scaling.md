kind: **BREAKING**: `Tcgen05Mma::block_scale`, block-scaled `tcgen05.mma` in the oracle
---
`Stmt::Tcgen05Mma` gains `block_scale: Option<Tcgen05BlockScale>` (new types `Tcgen05BlockScale` and `Tcgen05ScaleKind`): the
`.kind::mxf8f6f4` (`K = 32`, one `ue8m0` scale per row), `.kind::mxf4` (`K = 64`, packed FP4, two scales) and
`.kind::mxf4nvf4` (`K = 64`, two or four scales, `ue8m0` or `ue4m3`) products, with the scale matrices read from tensor memory
at the word and byte the PTX ISA 9.5 figures give (`SFA_ID`, `SFB_ID`, lane `l` of column `c` is row or column `32 c + l`). The
oracle traps `TmemMisuse` when the scale of `B` is not duplicated to all four 32-lane partitions. Not built: the 128-lane
`sm_107f` layout, the `K = 96` and `K = 128/256` block forms, `ue5m3`, `m = 64`, six-bit types. IR and oracle only; serial C
refuses. Checked by `kernel_tcgen05_block_scaled.rs` against a reference written from the figures; five seeded mutations of the
scale read (chunk index, column, byte offset, partition check) each turn it red.
