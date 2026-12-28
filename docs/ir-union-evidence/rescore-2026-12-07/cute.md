# Re-score at 68131f94: CuTe / CuTe DSL (`docs/ir-union-surveys/cute.md`)

Measured at 68131f94, read-only; nothing was built or run. A status rests on a code symbol and a test name found by grep at that ref (a name present is not proof the test passes). Row numbering and row set are those of the 2026-11-25 file.

## Counts

| Ref | Yes | Partial | No | n/a | Total |
|---|---|---|---|---|---|
| b21af35c | 11 | 41 | 13 | 1 | 66 |
| 68131f94 | 22 | 36 | 7 | 1 | 66 |

Up: 16 rows (10 Partial to Yes: 3, 6, 7, 10, 11, 12, 15, 32, 48, 66; 1 No to Yes: 38; 5 No to Partial: 17, 23, 24, 27, 57). Down: none. The cited tests of the earlier Yes rows (1, 2, 4, 5, 8, 9, 29, 37, 41, 54, 60) were found (test names, or the test files for row 60).

Scoring note (replaced 2026-12-27): a row closes on a recipe when the recipe's test fails on a mutant and the row names no other open part; the closed rows are listed in [`../recipe-closures-2026-12-27.md`](../recipe-closures-2026-12-27.md). The statuses below were measured under the earlier rule, which did not count a recipe.

## Changed rows

Paths: `u` = `crates/unpopped/src`, `ut` = `crates/unpopped/tests`, `v` = `crates/unpopped-vocab/src/layout_algebra`, `vt` = `crates/unpopped-vocab/tests`.

| # | Change | Evidence (symbol ; test) |
|---|---|---|
| 3 | Partial to Yes | `v/dynamic.rs:DynLayout`, `u/exec.rs:AllocDecl::dyn_layout` ; `vt/layout_dynamic.rs::the_text_a_static_layout_refuses_parses_binds_and_gives_the_static_layout`, `ut/kernel_dyn_layout.rs::one_kernel_runs_under_every_argument_set_that_binds_to_an_accepted_layout`. `dyn_layout` is on Shared/Private only; a Global operand uses its own shape and stride |
| 6 | Partial to Yes | `v/structural.rs:{group, append, prepend, replace, dice, filter, filter_zeros}` ; `vt/layout_algebra_structural.rs::group_is_a_pure_regrouping`, `::dice_and_slice_partition_the_modes`, `::filter_keeps_the_image_and_drops_dead_modes` |
| 7 | Partial to Yes | `v/variants.rs:coalesce_profile` ; `vt/layout_algebra_variants.rs::coalesce_by_profile_merges_inside_a_mode_only` |
| 10 | Partial to Yes | `v/variants.rs:{zipped_divide, tiled_divide, flat_divide}` ; `vt/layout_algebra_variants.rs::every_divide_variant_agrees_with_the_per_mode_definition` |
| 11 | Partial to Yes | `v/variants.rs:{blocked_product, raked_product, zipped_product, tiled_product, flat_product}` ; `::every_product_variant_agrees_with_the_per_mode_definition` |
| 12 | Partial to Yes | `v/ordered.rs:{max_common_vector, max_common_layout}` ; `vt/layout_algebra_ordered.rs::the_common_layout_and_vector_agree_with_a_brute_force_reading` (the module notes its reading is not verified against CuTe's header) |
| 15 | Partial to Yes | `AllocDecl::layout`, `u/kernel.rs:OperandLayout::Canonical{swizzle}`, `v/swizzle.rs:ComposedLayout` ; `ut/kernel_alloc_layout.rs::the_swizzle_is_read_over_elements_for_a_wide_element`, `ut/kernel_wgmma.rs::every_fragment_value_is_the_reference_product_under_each_swizzled_layout` |
| 17 | No to Partial | `AllocDecl::layout` (element type, space, layout) ; `ut/kernel_alloc_layout.rs::a_layout_permutes_storage_and_changes_no_result`, `ut/kernel_c_recipes_tiles.rs::cute_17_tensor_with_a_hierarchical_layout`. No tensor value |
| 23 | No to Partial | `v/tile.rs:local_tile` ; `vt/layout_algebra_tile.rs::every_tile_holds_the_elements_the_definition_names_and_the_tiles_cover_once`, `ut/kernel_c_recipes.rs::cute_23_local_tile_at_the_block_coordinate` |
| 24 | No to Partial | `v/tile.rs:{local_partition, inner_partition, outer_partition}` ; `vt/layout_algebra_tile.rs::every_thread_holds_its_strided_share`, `ut/kernel_c_recipes.rs::cute_24_local_partition_gives_each_thread_its_strided_share` |
| 27 | No to Partial | `v/tile.rs:retile` ; `vt/layout_algebra_tile.rs::retile_re_expresses_the_same_elements_over_another_shape`, `ut/kernel_c_recipes_mma.rs::cute_27_partition_s_d_with_retile_through_a_register_fragment` |
| 32 | Partial to Yes | `u/mma_sm80.rs`, `u/mma_sm80_8bit.rs`, `MmaAtom::nvidia_m16n8k8_tf32_f32` ; `ut/mma_atoms_sm80.rs::the_k4_tf32_atom_places_and_runs_and_carries_the_flag`, `ut/mma_atoms_8bit.rs::the_fp8_atoms_place_and_run_including_a_different_type_for_b`, `ut/kernel_mma.rs::the_s8_atom_computes_d_through_the_ptx_fragment_tables` |
| 38 | No to Yes | `u/mma_sm80_8bit.rs:nvidia_m16n8k32_f8f6f4` ; `ut/mma_atoms_f8_pairs.rs::every_f8f6f4_pairing_places_and_runs_into_either_accumulator` |
| 48 | Partial to Yes | int4, b1, fp6, fp4, tf32 atoms; packed locals ; `ut/mma_atoms_int4.rs::the_int4_atoms_run_in_the_oracle`, `ut/mma_atoms_b1.rs::the_m16n8k256_b1_atoms_place_and_run`, `ut/mma_atoms_8bit.rs::the_fp6_and_fp4_k32_atoms_run`, `ut/kernel_packed.rs::a_lane_wise_operator_applies_to_the_same_lane`, `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs::narrow_float_lanes_agree_at_4_and_8_lanes` |
| 57 | No to Partial | `u/schedule.rs:{ScheduleSpec, WorkDivision}` on `KernelFn` ; `ut/kernel_schedule_carrier.rs::check_kernel_gives_the_verdict_check_schedule_gives_for_every_fixture`, `ut/kernel_gemm_family.rs::split_k_with_a_device_barrier_fixup_equals_the_unsplit_product`. The oracle ignores the schedule |
| 66 | Partial to Yes | Same item as row 3 ; `ut/kernel_c_recipes_tiled.rs::cute_3_66_dynamic_extents_and_leading_dimension` |

Judgement calls: row 66 (a Global operand takes runtime strides as index arithmetic, not as a `DynLayout`); row 57 moved while row 55 did not (`ScheduleSpec` names the work division, but holds only a stage count for pipelines).

## Every row that is not a full Yes

Row 65 is n/a. 43 rows: 36 Partial, 7 No. IR and oracle are Yes / Partial / No.

| # | Capability | IR | Oracle | Missing | Blocker | PRs |
|---|---|---|---|---|---|---|
| 13 | ordered/identity layout, recast | Partial | Yes | `make_identity_layout` (needs basis strides, see 44) | REVIEW | with 44 |
| 14 | Reshape over non-contiguous producers | Partial | Yes | nested composition; rank-changing `View::Reshape` address math | READY | 1 |
| 16 | Shape expressions | Partial | Yes | `ShapeExpr` is only `SameAs`; no CeilDiv/Mod/Min/Max/Tuple/Select | READY | 1 |
| 17 | Tensor value | Partial | Yes | an SSA tensor value, owning and view engines | READY | 3-4 |
| 18 | Address-space pointers | Partial | Yes | generic-space, tensor-memory and distributed-memory pointers (`Place::Ptr` covers buffers and allocations) | READY | 1-2 |
| 19 | smem struct, Align, MemRange | Partial | Yes | named struct of arrays (`align_bytes` exists) | READY | 1 |
| 20 | Register fragments, TensorSSA | Partial | Yes | a vector value over a layout (packed locals now run) | READY | 1-2 |
| 21 | Cache/evict hints on load/store | Partial | Yes | hints on plain `Load`/`Store`, evict policy | READY | 1 |
| 22 | Slice, domain_offset, recast | Partial | Yes | tensor-level statements | READY | with 17 |
| 23 | local_tile | Partial | Yes | tensor-level operation | READY | with 17 |
| 24 | local/outer/inner partition | Partial | Yes | tensor-level operation | READY | with 17 |
| 25 | TV layout and composition | Partial | Yes | TV layout as data outside `MmaAtom` (lane maps are fixed) | READY | with 17 |
| 26 | partition_A/B/C | No | Partial | an operation bound to a TiledMma (recipe only) | READY | 2 |
| 27 | partition_S/D, retile | Partial | Yes | `PartitionCopy` | READY | 1-2 |
| 28 | Thread/block/cluster/warp ids | Partial | Yes | smid and clock reads (`ClusterCtaRank`, `ClusterCtaId`, `ClusterDim`, `WarpgroupId` now exist; `ut/kernel_cluster_ids.rs::the_warpgroup_is_four_subgroups_of_threads`) | REVIEW | 1 |
| 30 | TiledMMA, ThrMMA | No | Partial | the tiled-MMA object (recipe only) | READY | 2 |
| 31 | cute.gemm over mode patterns | Partial | Yes | gemm over tensor values | READY | 2 |
| 33 | WGMMA | Partial | Yes | f16 accumulate, integer, b1, mixed and sparse inputs | READY | 2 |
| 34 | tcgen05/UMMA | Partial | Yes | CTA pairs, tensor-memory A, integer, sparse, block-scaled kinds | REVIEW | 3 |
| 35 | Runtime MMA fields | Partial | Yes | disable-output-lane, collector op | READY | 1 |
| 36 | Block-scaled MMA | Partial | Yes | tcgen05 block-scaled forms (warp-level atoms run) | READY | 1-2 |
| 39 | Rank > 2, multi-K, batched | Partial | Yes | plan-layer multi-batch and nested modes, two-K ops | LANE (KISS, Fuel) | 2-3 |
| 40 | CopyAtom/TiledCopy, fill, axpby | Partial | Yes | copy-atom and tiled-copy objects, Fill, Axpby statements | READY | 2-3 |
| 42 | ldmatrix/stmatrix | Partial | Yes | padded 6-bit and 4-bit unpack forms | TRIGGER (a stated source, or hardware that runs them) | 1 |
| 43 | TMA family | No | No | tensor-map descriptor and every tensor copy | REVIEW | 5-6 |
| 44 | TMA coordinate tensors | No | No | basis-element strides | REVIEW | with 43 |
| 45 | Bulk copies | Partial | Yes | S2G, cluster S2S, byte-masked S2G | REVIEW | 2 |
| 46 | TMEM copies | Partial | Yes | `tcgen05.st`, shared-to-tensor copy (its source mapping is not yet read), other shapes, load-with-reduce | READY | 2 |
| 47 | Predication and identity tensors | Partial | Yes | predicate and identity tensor values (recipe runs) | READY | 1 |
| 49 | Barriers, warp sync with mask | Partial | Yes | warp sync with a member mask | REVIEW | 1 |
| 50 | Warp collectives | Partial | Yes | `elect_one`, `match.all` (`match.any` and `vote.uni` now exist) | REVIEW | 1 |
| 51 | Cluster sync | Partial | Yes | split arrive/wait at cluster scope | REVIEW | 1 |
| 52 | mbarrier | Partial | Yes | peer-CTA arrive, init fence, `expect_tx` alone, test/try wait | REVIEW | 1-2 |
| 53 | Proxy and tmem fences | Partial | Yes | tensormap and directed release/acquire proxy fences, tmem view fences (shared and global async fences exist) | READY | 1-2 |
| 55 | PipelineState | No | Partial | a stage index and phase node (ring and double-buffer kernels run) | READY | 1 |
| 56 | Pipeline variants | No | No | producer/consumer kinds, groups | READY | 1-2 |
| 57 | CLC, persistent, stream-K | Partial | Partial | cluster-launch-control fetch; an emitter or oracle that applies the division | REVIEW | 1-2 |
| 58 | Warp specialisation | Partial | Partial | role region, register reallocation | REVIEW | 1 |
| 59 | Atomics | Partial | Yes | float max/min | READY | 1 |
| 61 | Bit and fast-math intrinsics | Partial | Yes | bfe, bfi, mul_hi (`Popc`, `Clz`, `Brev` now exist) | READY | 1 |
| 62 | Launch configuration | Partial | Partial | fallback cluster, PDL launch attribute, two-launch ordering | READY | 1-2 |
| 63 | Multi-kernel host graph | No | No | a host program layer | OUTSCOPE | 0 |
| 64 | Compile-time evaluation | Partial | Partial | compile-time control flow in the IR | REVIEW | 2-3 |

Blockers: READY 27, REVIEW 13, TRIGGER 1, LANE 1, OUTSCOPE 1, DECISION 0. The tensor-value question that blocked 14 rows was ruled on 2026-11-26; under the same date's re-disposition, waiting for a consumer no longer blocks rows 20 and 62.
