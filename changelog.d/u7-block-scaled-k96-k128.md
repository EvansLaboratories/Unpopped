kind: **BREAKING**: block-scaled `tcgen05.mma` at `K = 96` and `K = 128`, and the 128-lane scale A layout (U7)
---
`Tcgen05BlockScale` gains `k` (32 for `.kind::mxf8f6f4`; 64, 96 or 128 for `.kind::mxf4` and `.kind::mxf4nvf4`) and
`sfa_128_lane` (the `sm_107f` layout in which row `r` of the scale of `A` is held by lane `r` of one column). Code that
builds the struct must set both: `k: 32` or `k: 64` and `sfa_128_lane: false` keep the previous meaning. `vec` is now
`K / 32` (`.block32`) or `K / 16` (`.block16`, `mxf4nvf4`), so 3, 6 and 8 are admitted, and a row whose scale bytes pass
the end of a tensor-memory word continues one column group on. Checker and interpreter only; `unpopped-cpu-c` still
refuses block scaling. Layouts were read from the figures of PTX ISA 9.5 section 9.7.18.10.7 and checked against a
reference written separately from the interpreter, `tests/kernel_tcgen05_block_scaled.rs`. Still refused: `m` other than
128 (PTX's shape table gives the block-scaled kinds `M = 128`) and `mxf8f6f4` at `K = 64`.

The scale of `.kind::mxf4nvf4` may also be `F8UE5M3` (`.ue5m3`, `sm_107f`). The `mma.sync` block-scaled atoms still
refuse it: PTX gives `mma.sync` no `.ue5m3` form.
