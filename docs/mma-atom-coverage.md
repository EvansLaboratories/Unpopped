<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# MMA atom coverage (ROADMAP U7 theme 3): which PTX `mma` shapes are atoms

State of the dense NVIDIA `mma.sync.aligned` shapes as data (`MmaAtom` constructors). Source: public PTX ISA 9.5, section 9.7.16.1 "Matrix Shape", Table 44, pp. 510-512 (text of the PDF, outside every repo; no text copied). Fragment layouts are read from sections 9.7.16.5.1-.13 and cross-checked against CUTLASS `mma_traits_sm80/sm89/sm90.hpp` (`main` 5c179ede). Page numbers are given where this lane read the section; "section only" means the section was identified but its pages were not recorded. Written 2026-11-27, at `origin/main` a0a406db plus #491. Not legal advice; patent wording for the 8-bit rows is in each PR body (519 B; US12314717B2: applies 519 B; wrapper read 2026-11-27; not a clearance; no attorney; findings not advice).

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
| m8n8k128, m16n8k128, m16n8k256 | b1 -> s32 (`.and` / `.xor` + popc) | done (#511): the atom with `bit_op`; no packed or vector popc statement (US10452398B2); oracle runs | 9.7.16.5.5, .12, .13 |
| m16n8k32 | e3m2, e2m3, e2m1 -> f32 | done (#504); all five types for A and for B with an f16 or f32 accumulator via `nvidia_m16n8k32_f8f6f4`; single source; oracle runs | 9.7.16.5.10 Figures 91, 93-95 |
| m16n8k32 mxf8f6f4, m16n8k64 mxf4nvf4 | block scale `ue8m0` / `ue4m3`, f32 | done (#504); SINGLE source (CUTLASS `mma_traits_sm120.hpp` at 5c179ede); PTX Figures 46-48 (images, printed pp. 516-517) unread: a person should read them; selectors fixed at 0; placement-only | 9.7.16.3 |
| all `mma.sp` shapes | sparse A | HELD (no sparse atoms) | 9.7.16.6 |
| wmma m16n16k16, m8n32k16, m32n8k16 (f16, bf16 -> f32); m8n8k4 (f64 -> f64) | f16, bf16, f64 | NOT an atom (PTX 9.7.16.4 leaves the fragment layout unspecified); DONE as T2 tile conformance kernels with an origin and a row stride, against a hand product, two value mutants each: `tests/kernel_tile_shapes.rs` | 9.7.16.4 (p. 518 on) |
| wmma f16 accumulator (`.f16` D/C), Apple `half` accumulator | f16, bf16 -> f16, bf16 | DONE as T2 tiles (ROADMAP U72): `TileMma` admits an `F16`/`BF16` accumulator over `F16`/`BF16` operands, one rounding of the exact `f64` sum; `tests/kernel_tile_half_accum.rs`, `tests/kernel_tile_mma_shapes.rs` | 9.7.16.4 |
| wmma m16n16k8 | tf32 -> f32 | DONE as T2 tiles (ROADMAP U73): `AllocDecl::tf32_tile` operands, F32 C/D; `tests/kernel_tile_tf32.rs`, `docs/design-tf32-tile.md` | 9.7.16.4 |
| wmma | u8/s8, u4/s4 -> s32; b1 -> s32 | integer forms DONE as T2 tiles (ROADMAP U74): `S8`/`U8`/`S4`/`U4` operands, `S32` accumulator, wrapping; `tests/kernel_tile_int.rs`; `.satfinite` not modelled; b1 DONE as a statement only (U75, `AllocDecl::b1_tile`, `tests/kernel_tile_b1.rs`): lowering held on a patent read | 9.7.16.4 |
| Apple `simdgroup_matrix` 8x8x8 | half, bfloat, float | T2 opaque tile (MSL leaves the lane mapping unspecified); DONE as conformance kernels in `tests/kernel_tile_shapes.rs` (accumulator F32 for every element type; a half accumulator is admitted since U72, row above) | `docs/design-opaque-tile-mma.md` |
| wgmma `m64nNk32` | e4m3, e5m2 (A = B type) -> f32 | `Stmt::Wgmma` (a statement, not an `MmaAtom`): shared or register A; mixed types and f16 D not expressible; oracle runs `tests/kernel_wgmma.rs`; applies 519 B; wrapper read 2026-11-27; not a clearance; no attorney; findings not advice | 9.7.17.5 (pp. 655-658); register A: 9.7.16.5.10 per warp and CUTLASS `GMMA::ALayout_64x32` (5c179ede) |
| wgmma `m64nNk8`, tcgen05 `.kind::tf32` | tf32 -> f32 | `Stmt::Wgmma` and `Stmt::Tcgen05Mma` with `ab: F32`; oracle runs `tests/kernel_wgmma.rs`, `tests/kernel_tcgen05.rs`; US11126428B2 cl15 needs more; board 557 A; not a clearance; no attorney | 9.7.17.5; register A: 9.7.16.5.7 per warp and CUTLASS `GMMA::ALayout_64x8` (5c179ede) |
