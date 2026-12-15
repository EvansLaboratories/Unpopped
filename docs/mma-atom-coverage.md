<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# MMA atom coverage (ROADMAP U7 theme 3): which PTX `mma` shapes are atoms

State of the dense NVIDIA `mma.sync.aligned` shapes as data (`MmaAtom` constructors). Source: public PTX ISA 9.5, section 9.7.16.1 "Matrix Shape", Table 44, pp. 510-512 (text of the PDF, outside every repo; no text copied). Fragment layouts are read from sections 9.7.16.5.1-.13 and cross-checked against CUTLASS `mma_traits_sm80/sm89/sm90.hpp` (`main` 5c179ede). Page numbers are given where this lane read the section; "section only" means the section was identified but its pages were not recorded. Written 2026-11-27 at `origin/main` a0a406db plus #491; **refreshed 2026-12-15 at `origin/main` ba848267** (rows below the dense table marked *new* or *changed* are the refresh; the PTX figures were not re-read except where a row says so).

| Shape | Types (A, B -> C/D) | Status | Constructor / source |
|---|---|---|---|
| m16n8k8 | f16, bf16 -> f32 | done (#473) | `mma_sm80.rs`; 9.7.16.5.7 pp. 555-561 |
| m16n8k16 | f16, bf16 -> f32 | done (earlier) | `mma.rs` |
| m16n8k4 | tf32 -> f32 | done (#473) | `mma_sm80.rs`; 9.7.16.5.6 pp. 549-553 |
| m16n8k8 | tf32 -> f32 | done (earlier) | `mma.rs` |
| m8n8k4 | f64 -> f64 | done (#473) | `mma_sm80.rs`; 9.7.16.5.2 pp. 537-538 |
| m16n8k4, k8, k16 | f64 -> f64 | done (#485) | `mma_f64.rs`; 9.7.16.5.6, .7, .8 (k16: Figures 83, 85, 86 pp. 564-567) |
| m16n8k32 | s8 -> s32 | done (earlier) | `mma.rs` |
| m16n8k32 | u8, s8/u8 mixed -> s32; e4m3, e5m2 incl. A != B -> f32 | done (#484) | `mma_sm80_8bit.rs`; 9.7.16.5.10 pp. 572-576 |
| m16n8k16 | s8, u8, mixed -> s32 | done (#504); single source; oracle runs | `mma_sm80_8bit.rs`; 9.7.16.5.9 pp. 568-571 |
| m8n8k16 | u8/s8, mixed -> s32 | done (#504); single source; oracle runs | 9.7.16.5.3, Figures 59-61 pp. 540-542 |
| m8n8k4 | f16 -> f16/f32 (`.row`/`.col` variants) | done (#513, U70): `MmaAtom::with_groups`, `.row`/`.col`, f16 or f32; oracle runs | 9.7.16.5.1 (pp. 531-536) |
| m16n8k16 | e4m3, e5m2 incl. A != B -> f32 | done (#504; f16 accumulator via `nvidia_m16n8k16_fp8`); single source (PTX only); oracle runs | 9.7.16.5.9, Figures 87-89 pp. 568-571 |
| m8n8k32, m16n8k32, m16n8k64 | u4/s4, mixed -> s32 | done (#504, #506); single source; oracle runs | 9.7.16.5.4 pp. 542-545; .10 pp. 571-575; .11 pp. 577-582 |
| m8n8k128, m16n8k128, m16n8k256 | b1 -> s32 (`.and` / `.xor` + popc) | done (#511): the atom with `bit_op`; no packed or vector popc statement; oracle runs | 9.7.16.5.5, .12, .13 |
| m16n8k32 | e3m2, e2m3, e2m1 -> f32 | done (#504); all five types for A and for B with an f16 or f32 accumulator via `nvidia_m16n8k32_f8f6f4`; single source; oracle runs | 9.7.16.5.10 Figures 91, 93-95 |
| m16n8k32 mxf8f6f4, m16n8k64 mxf4nvf4 | block scale `ue8m0` / `ue4m3`, f32 | done (#504); two sources for the scale lanes (CUTLASS `mma_traits_sm120.hpp` at 5c179ede; the PTX 9.7.16.3 selection figures, `tests/mma_block_scale_lanes.rs`); selectors fixed at 0; placement-only | 9.7.16.3 |
| m16n8k16 `mma.sp` | f16, bf16 -> f32, 2:4 sparse A, ordered metadata | *changed*: built (#725, U109): `MmaAtom::nvidia_m16n8k16_sparse_f16_f32` and `_bf16_f32`; lowering is the NVIDIA emitter's, refused by name elsewhere. Every other `mma.sp` shape stays HELD | 9.7.16.6 |
| wmma m16n16k16, m8n32k16, m32n8k16 (f16, bf16 -> f32); m8n8k4 (f64 -> f64) | f16, bf16, f64 | NOT an atom (PTX 9.7.16.4 leaves the fragment layout unspecified); DONE as T2 tile conformance kernels with an origin and a row stride, against a hand product, two value mutants each: `tests/kernel_tile_shapes.rs` | 9.7.16.4 (p. 518 on) |
| wmma f16 accumulator (`.f16` D/C), Apple `half` accumulator | f16, bf16 -> f16, bf16 | DONE as T2 tiles (ROADMAP U72): `TileMma` admits an `F16`/`BF16` accumulator over `F16`/`BF16` operands, one rounding of the exact `f64` sum; `tests/kernel_tile_half_accum.rs`, `tests/kernel_tile_mma_shapes.rs` | 9.7.16.4 |
| wmma m16n16k8 | tf32 -> f32 | DONE as T2 tiles (ROADMAP U73): `AllocDecl::tf32_tile` operands, F32 C/D; `tests/kernel_tile_tf32.rs`, `docs/design-tf32-tile.md` | 9.7.16.4 |
| wmma | u8/s8, u4/s4 -> s32; b1 -> s32 | integer forms DONE as T2 tiles (ROADMAP U74): `S8`/`U8`/`S4`/`U4` operands, `S32` accumulator, wrapping; `tests/kernel_tile_int.rs`; `.satfinite` not modelled; b1 DONE (U75, `AllocDecl::b1_tile`, `tests/kernel_tile_b1.rs`): the oracle counts one scalar `popc` per 32-bit word and `mma_b1::b1_tile_atom` picks the `.b1` atom by shape; a per-field vector popcount or a popc-then-compare lowering is held | 9.7.16.4 |
| Apple `simdgroup_matrix` 8x8x8 | half, bfloat, float | T2 opaque tile (MSL leaves the lane mapping unspecified); DONE as conformance kernels in `tests/kernel_tile_shapes.rs` (accumulator F32 for every element type; a half accumulator is admitted since U72, row above) | `docs/design-opaque-tile-mma.md` |
| wgmma `m64nNk16` | f16, bf16 -> f32 (also f16 accumulator, rounded once) | `Stmt::Wgmma`: shared or register A; row-major oracle layout, the PTX canonical layout K-major or MN-major, and the 32/64/128-byte swizzles; fence, commit and wait modelled; `tests/kernel_wgmma.rs` | 9.7.17.5 |
| wgmma `m64nNk32` | e4m3, e5m2, mixed through `b_ty` -> f32 or f16; s8, u8, mixed signedness through `b_ty` -> s32 (wraps, or `satfinite`) | *changed*: `Stmt::Wgmma` (a statement, not an `MmaAtom`): shared or register A; K-major only, because PTX gives these types no `imm-trans`; oracle runs `tests/kernel_wgmma.rs` | 9.7.17.5 (pp. 655-658); register A: 9.7.16.5.10 per warp and CUTLASS `GMMA::ALayout_64x32` (5c179ede) |
| wgmma `m64nNk8` | tf32 -> f32 (operands rounded to tf32) | `Stmt::Wgmma` with `ab: F32`; shared or register A, K-major only; `tests/kernel_wgmma.rs`; board 557 A | 9.7.17.5; register A: 9.7.16.5.7 per warp and CUTLASS `GMMA::ALayout_64x8` (5c179ede) |
| wgmma `m64nNk256` | b1 -> s32, `.and.popc` | *new*: built (#808, U7), IR and oracle only; row-major tiles, A in shared memory, no `.xor`; `tests/kernel_wgmma_b1.rs` | 9.7.17.5 |
| wgmma sparse, wgmma with a tensor-memory operand | | HELD | |
| tcgen05 `.kind::f16`, `::tf32`, `::i8` | f16, bf16, tf32, s8/u8 -> f32 / s32 | `Stmt::Tcgen05Mma` (one-CTA form and the CTA pair), IR and oracle only; `.kind::tf32` shares `tests/kernel_tcgen05.rs` with `Wgmma`; output-lane disable built | 9.7.18 |
| tcgen05 block scaled | `.kind::mxf8f6f4` K = 32; `.kind::mxf4`, `.kind::mxf4nvf4` K = 64, 96, 128 | *new*: `Tcgen05Mma::block_scale`; scale types ue8m0, ue4m3, ue5m3 (`sm_107f`); the 128-lane layout of scale A; `tests/kernel_tcgen05_block_scaled.rs` | 9.7.18.10.7 (Figures 237-269) |
| tcgen05 block scaled, other shapes | `.kind::mxf8f6f4` K = 64; K = 256 | `K = 64`: **declined, source conflict**: PTX 9.5 states `scale_vec::1X` for the whole kind (one scale per row), while CUTLASS `mma_traits_sm107.hpp` gives K = 64 with a 32-element scale block, i.e. two. Only an `sm_107` run settles it; until then it stays refused. `K = 256`: **no such shape**: PTX 9.5 Table 50 lists dense K of 32 or 64 (`mxf8f6f4`) and 64, 96 or 128 (`mxf4`, `mxf4nvf4`) only | 9.7.18.2.1 Table 50 |
| tcgen05 `ld`, `st`, `cp`, `shift`, `wait`, `commit` | tensor-memory movement | *new*: the 32x32b, 16x64b, 16x128b, 16x256b and 16x32bx2 shapes of `ld`/`st` as `TmemShape`, `.pack::16b`/`.unpack::16b`, `wait::ld`/`::st`, `ld.red` min/max, `.spcompress` (2:4, `.32x32b`, f32, `.b2` indices; kept values and index words as data, no sparse MMA consuming them), multicast commit; IR and oracle only. HELD: A from tensor memory, `.sp`, `.ws`, collector forms, `.ashift` | 9.7.18 |
| Apple, AMD and other MMA atoms | | AMD `mfma`/`wmma` atoms are U114 (no constructor from shapes alone); Apple is the opaque tile row above | |
