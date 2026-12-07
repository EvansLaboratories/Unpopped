# Mojo / MAX: IR coverage re-score at 68131f94

Survey: `docs/ir-union-surveys/mojo.md`. Previous measurement: `docs/ir-union-evidence/rescore-2026-11-25/mojo.md` at b21af35c. Measured set: 73 rows, as in `docs/ir-union-rescore.md`; rows 42, 56 and 65 (parenthetical status in the survey) are excluded. Row numbers stay in file order over all 76. Read-only: nothing was built or run. "Yes" needs IR = Yes and oracle = Yes, with a code symbol and a test name found at the ref.

## Counts

| Ref | Yes | Partial | No | n/a | Total |
|---|---|---|---|---|---|
| b21af35c | 30 | 33 | 7 | 3 | 73 |
| 68131f94 | 36 | 30 | 4 | 3 | 73 |

Status up: 3, 17, 31, 37, 48, 49 (to Yes) and 44 (No to Partial). No status moved down. The 30 earlier Yes rows keep their score: every test file the 11-15 and 11-25 files cite exists, and every cited test function except `a_packed_local_is_a_pinned_gap` (a Partial row, 52; the gap it pinned is closed). Assertions were not re-read.

Blockers of the 34 rows that are not Yes: READY 14, REVIEW 11, LANE 2, OUTSCOPE 7, DECISION 0, TRIGGER 0. "Waits for a consumer" is no longer a blocker (2026-11-26).

## Changed rows

Paths are under `crates/unpopped/` unless stated.

| # | Capability | Change (IR / oracle) | Evidence: symbol ; test |
|---|---|---|---|
| 3 | Cluster ids | Partial to Yes | `src/exec.rs:ExecId::{ClusterCtaRank, ClusterCtaId, ClusterDim}` ; `tests/kernel_cluster_ids.rs::the_cluster_ctaid_is_the_block_index_modulo_the_cluster_on_each_axis`, `tests/kernel_cluster_rank.rs::the_rank_counts_x_fastest_inside_each_cluster`. Cluster index is `BlockIdx / ClusterDim` (judgement call, as `global_idx` in row 1) |
| 17 | schedule_barrier | No to Yes | `src/kernel.rs:Stmt::ScheduleHint` ; `tests/schedule_hint.rs::a_kernel_with_hints_computes_the_same_bytes_as_without_them`. A hint with no semantics, scored as the unroll hint in row 57 |
| 31 | Mixed-dtype contraction | Partial to Yes | `src/kernel.rs:Stmt::Mma` with `MmaAtom` ; `tests/mma_atoms_f8_pairs.rs::every_f8f6f4_pairing_places_and_runs_into_either_accumulator`, `tests/kernel_gemm_mixed_dtype.rs::the_mixed_dtype_gemm_matches_the_host_loop`. Judgement call: scored on the kernel layer; the plan-layer `Access::Contraction` still has one operand dtype (ROADMAP U46) |
| 37 | Swizzle / ComposedLayout | Partial to Yes | `src/exec.rs:AllocLayout` (`swizzle`), `OperandLayout` ; `tests/kernel_alloc_layout.rs::the_swizzle_is_read_over_elements_for_a_wide_element`, `tests/kernel_wgmma.rs::every_fragment_value_is_the_reference_product_under_each_swizzled_layout`. No named `ldmatrix` swizzle constructor; tensor-map swizzle modes are counted in row 35 |
| 44 | float8_e3m4 | No to Partial (Partial / Partial) | `ElementKind::F8E3M4` ; `tests/cast_fp8_union.rs::every_f8e3m4_code_round_trips_through_the_oracle`. A buffer of it is refused: `tests/union_batch1_dtypes.rs::the_declined_set_is_exactly_f8e3m4` |
| 48 | int128/256, uint128/256 | No to Yes | wide-integer `ElementKind`s in the kernel oracle ; `tests/kernel_wide_int.rs::the_128_bit_arithmetic_matches_rusts_integers`, `tests/kernel_wide_int_256.rs::the_256_bit_add_and_sub_match_the_limb_pair_model` |
| 49 | Machine-word index type | Partial to Yes | `plan::is_index_dtype` (8 integer types) ; `crates/unpopped-cpu-c/tests/kernel_emit_gather_scatter_agrees.rs::gathers_agree_for_every_policy_and_index_type` |
| 6 | Address spaces on pointers | still Partial; pointer values landed | `src/kernel.rs:Place::Ptr`, `Stmt::SetPtr` ; `tests/kernel_ptr.rs::base_offset_and_select_reach_the_right_element` |
| 10 | Tensor memory | still Partial; alloc/dealloc landed | `Stmt::{Tcgen05Alloc, Tcgen05Dealloc}` ; `tests/kernel_tcgen05.rs::tensor_memory_read_after_its_deallocation_traps` |
| 19 | Fences | still Partial; async proxy fence | `Stmt::ProxyFence` ; `tests/kernel_proxy_fence_global.rs::a_generic_global_store_then_an_async_read_needs_the_writers_fence` |
| 22 | vote / match / elect | still Partial; match_any, uniform vote | `CollectiveKind::MatchAny`, `VoteKind::Uniform` ; `tests/kernel_collective.rs::match_any_gives_each_lane_the_mask_of_lanes_with_the_same_bits` |
| 27 | wgmma | still Partial; layouts, swizzle, register A, fp8, tf32 | `Stmt::Wgmma` ; `tests/kernel_wgmma.rs::a_in_registers_agrees_with_a_in_shared_memory` |
| 28 | tcgen05 / UMMA | still Partial; layouts, m=64, fp8/fp4/tf32, f16 accumulator | `Stmt::{Tcgen05Mma, CopyUnpack}` ; `tests/kernel_tcgen05.rs::fp4_tiles_filled_by_copy_unpack_give_the_reference_product` |
| 38 | LayoutTensor / TileTensor | still Partial; runtime-dim layouts | `AllocDecl::dyn_layout` ; `tests/kernel_dyn_layout.rs::one_kernel_runs_under_every_argument_set_that_binds_to_an_accepted_layout` |
| 39 | LayoutTensor ops | oracle No to Partial | tile and partition vocabulary run as index recipes ; `tests/kernel_c_recipes_tiled.rs` |
| 52, 53 | SIMD values and lane ops | oracle Partial to Yes | packed locals and vector access run ; `tests/kernel_packed.rs::a_packed_local_reads_back_each_lane_as_written` |
| 54 | SIMD reductions | oracle Partial to Yes | same, plus scalar `UnaryOp::Popc` ; `tests/kernel_bit_ops.rs` |

## Every row that is not Yes (34)

PR = estimate of Unpopped pull requests.

| # | Capability | IR | Oracle | Missing | Blocker | PR |
|---|---|---|---|---|---|---|
| 2 | lane_id, warp_id, sm_id | Partial | Yes | `sm_id`, clock registers | REVIEW | 0.5 |
| 5 | Cluster launch control, PDL | Partial | Partial | `try_cancel` and persistent-kernel op; two-launch ordering oracle | REVIEW | 1 |
| 6 | AddressSpace on pointers | Partial | Yes | generic space, shared-cluster as a space, pointer arrays in kernel memory | REVIEW | 1-2 |
| 9 | Registers; warpgroup register realloc | Partial | Yes | runtime per-warpgroup register budget | REVIEW | 0.5 |
| 10 | Tensor memory | Partial | Yes | `tcgen05.cp`/`st`/`shift`, other `ld` shapes (`cp` first needs the descriptor walk read, ROADMAP U61) | READY | 1-2 |
| 11 | Cache hints on ld/st; buffer resources | Partial | Partial | hints on `Load`/`Store`/atomics, eviction policy, buffer resources | READY | 1 |
| 14 | syncwarp(mask) | Partial | Yes | lane mask on a barrier | REVIEW | 1 |
| 19 | Fences | Partial | Yes | mbarrier-init, tensormap and tensor-core fence forms | READY | 1 |
| 22 | vote, match, elect | Partial | Yes | `match_all`, `elect_one_sync` | REVIEW | 1 |
| 24 | Cluster collectives | Partial | Yes | cluster-scope `Collective` | READY | 1 |
| 27 | wgmma | Partial | Yes | `wgmma.fence`, mixed/integer/1-bit/sparse inputs, f16 accumulator, other transposed forms | READY | 1-2 |
| 28 | tcgen05 / UMMA | Partial | Yes | multicast arrive, block-scaled and sparse kinds | REVIEW | 2 |
| 29 | Reduction on tensor cores | No | n/a | a lowering choice for an existing reduction | OUTSCOPE | 0 |
| 30 | Two-CTA MMA, multicast | No | n/a | `cta_group::2` | REVIEW | with 28 |
| 33 | cp_async_bulk, prefetch, bulk reduce | Partial | Yes | shared to global, cluster destination, prefetch, reduce-on-store | REVIEW | 1-2 |
| 34 | TMA tensor copies | No | n/a | tensor-map descriptor and copies | REVIEW | 2-3 |
| 35 | TMA tile types, pipeline state | No | n/a | descriptor type, swizzle modes, pipeline-state object | REVIEW | with 34 |
| 38 | LayoutTensor / TileTensor | Partial | Partial | a tensor value (ruled in 2026-11-26), nested slicing, stage iterator | READY | 2-3 |
| 39 | LayoutTensor ops | Partial | Partial | tile/distribute/slice/copy statements on a tensor value | READY | 2 |
| 40 | ldmatrix-aware tile copy | Partial | Partial | no test composes an allocation layout with `CopyAsync` or `MatrixLoad` (0 files with both; each alone is found) | READY | 0.5 |
| 44 | float8_e3m4 | Partial | Partial | buffers and locals of the type; compute | READY | 0.5 |
| 52 | SIMD value type | Partial | Yes | widths above 128 bits; lane-wise forms of the remaining operators | READY | 1 |
| 53 | SIMD shuffle, interleave, rotate | Partial | Yes | no nodes (composable from `Pack`/`Extract`) | READY | 1 |
| 54 | SIMD reductions | Partial | Yes | no vector-reduce node | READY | with 53 |
| 55 | Masked / strided SIMD access | Partial | Yes | vector-typed masked and strided access (a packed mask is refused) | READY | 1 |
| 58 | Compile-time hardware queries | Partial | Yes | frontend specialisation | OUTSCOPE | 0 |
| 59 | vectorize / parallelize / tile | Partial | Yes | schedule choices | OUTSCOPE | 0 |
| 60 | MAX custom ops | Partial | Yes | host registration and shape inference | OUTSCOPE | 0 |
| 61 | Atomic API | Partial | Yes | atomic load and store, weak CAS, failure order | READY | 1 |
| 69 | Closures | Partial | Yes | no closure value; frontend lifts to `Call` | OUTSCOPE | 0 |
| 71 | Multi-vendor | Partial | Yes | HIP emitter (Baracuda), Metal emitter (Vulkane), AMD/Apple atoms | LANE | with 72 |
| 72 | AMD-specific ops | Partial | Yes | named operations instead of opaque externs; Baracuda states which | LANE | 1 |
| 73 | Inline MLIR, compile package | Partial | Yes | host compiler API | OUTSCOPE | 0 |
| 74 | Same source on CPU and GPU | Partial | Yes | a parallel CPU emitter | OUTSCOPE | 0 |

## Limits

- Absences checked by grep at the ref over `crates/`: atomic load/store and failure order, `MatchAll`, `ElectOne`, `Tcgen05Cp`, `VecReduce`, `CacheEviction` found nothing (control: the same searches find `MatchAny`, `Tcgen05Ld`, `AtomicRmw`).
- Blocker codes and PR counts are judgements. n/a rows (41, 75, 76) were not re-read.
