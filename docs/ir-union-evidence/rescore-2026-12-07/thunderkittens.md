# ThunderKittens re-score at 68131f94

Survey: `docs/ir-union-surveys/thunderkittens.md` (row numbering by file order, as before; the measured set is 58 of the 60 table rows: #34 and #50, parenthetical-status rows, both Yes, are excluded as in `docs/ir-union-rescore.md`). Previous measurement: `docs/ir-union-evidence/rescore-2026-11-25/thunderkittens.md`. Range: b21af35c..68131f944d51828bfcd0aef5748964b26e79551f (199 commits). Nothing was built or run: every status rests on a code symbol and a test name grepped at 68131f94.

| Ref | Yes | Partial | No | n/a |
|---|---|---|---|---|
| b21af35c | 19 | 29 | 8 | 2 |
| 68131f94 | **27** | **23** | **6** | 2 |

Up: 9 rows (4, 5, 7, 16, 29, 55, 60 Partial -> Yes; 30 No -> Yes; 17 No -> Partial). Down: none. Headline Yes = IR Yes and ORACLE Yes.

## Changed rows

Paths are under `crates/unpopped/tests/` unless named.

| # | Capability | Change | Evidence |
|---|---|---|---|
| 4 | Shared tile with swizzle | Partial -> Yes | `AllocDecl::layout`, `align_bytes`, `OperandLayout::Canonical{swizzle}`; `kernel_alloc_layout.rs::a_layout_permutes_storage_and_changes_no_result`, `the_swizzle_is_read_over_elements_for_a_wide_element`; `kernel_wgmma.rs::every_fragment_value_is_the_reference_product_under_each_swizzled_layout` |
| 5 | Shared vector `sv` | Partial -> Yes (judgement) | A `Shared` `AllocDecl` with alignment and layout; `kernel_c_recipes_tiles.rs::tk_5_shared_vector_with_alignment_broadcast_over_rows`. There is no separate vector type. |
| 7 | Tensor-memory tile, alloc/dealloc | Partial -> Yes (judgement) | `MemorySpace::Tensor`, `Stmt::Tcgen05Alloc`/`Tcgen05Dealloc`/`Tcgen05RelinquishPermit`; `kernel_tcgen05.rs::tensor_memory_used_without_an_allocation_traps`, `tensor_memory_read_after_its_deallocation_traps`. The tile is an allocation, not a value type. |
| 16 | Warpgroup `wgmma` | Partial -> Yes | `Stmt::Wgmma{a_regs, a_layout, b_layout, scale_d}`, `WgmmaCommit`, `WgmmaWait`, `ProxyFence`; `kernel_wgmma.rs::every_fragment_value_is_the_reference_product_with_a_in_registers`, `every_fragment_value_is_the_reference_product_under_each_canonical_layout` (includes MN-major operands), `the_result_lands_only_at_the_wait_that_covers_its_group`. Oracle only. |
| 17 | wgmma operand legality | No -> Partial | One input type for A and B; transposed fp8 and tf32 operands refused (`kernel_check/wgmma.rs`); `kernel_wgmma.rs::the_checker_applies_the_fp8_rules`, `the_checker_applies_the_tf32_rules`. Integer inputs are not modelled. |
| 29 | Block/warp/cluster sync and proxy fence | Partial -> Yes | `Stmt::ProxyFence{space}`; `kernel_wgmma.rs::a_tile_written_without_the_proxy_fence_traps_when_the_wgmma_reads_it`; `kernel_cluster.rs::a_cluster_barrier_makes_the_partials_of_a_cluster_visible_inside_it` |
| 30 | Async-proxy vs generic-proxy ordering | No -> Yes | `ProxyFence` over `Shared` and `Global`, `KernelTrap::MissingProxyFence`/`MissingProxyFenceGlobal`; `kernel_proxy_fence_global.rs::a_generic_global_store_then_an_async_read_needs_the_writers_fence`; `kernel_wgmma.rs::another_threads_fence_does_not_cover_a_write` |
| 55 | Packed 2-element register types | Partial -> Yes | Packed locals now run: `kernel_packed.rs::a_packed_local_reads_back_each_lane_as_written`; `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs::narrow_float_lanes_agree_at_4_and_8_lanes` |
| 60 | Metal 8x8 simdgroup base tile | Partial -> Yes | `MemorySpace::Tile`, `Stmt::TileLoad`/`TileMma`/`TileStore`; `kernel_tile_shapes.rs::apple_simdgroup_8x8x8_runs_as_a_tile_in_half_bfloat_and_float` |

New evidence, status unchanged: 1, 2, 3, 6, 38, 39 (recipe tests in `kernel_c_recipes*.rs`); 8, 20 (`kernel_complex_gemm.rs::both_forms_match_the_complex_reference_on_every_corpus`, interleaved F32); 9 (`DynLayout`); 18 (alloc, layouts, fp8/fp4/tf32, M=64, f16 D); 19 (`mma_atoms_blockscaled_run.rs::the_ue8m0_scaled_mxf8f6f4_atoms_run`, `the_ue4m3_scaled_mxf4nvf4_atom_runs`); 42 (`kernel_mbar_ring.rs::the_ring_delivers_every_item_in_order_on_every_corpus`); 54 (`F4E2M1` as MMA operand and through `Private`).

Yes rows from before: the cited test functions were grepped at 68131f94 and all exist. No downward move.

## Rows not a full Yes (29)

| # | Capability | IR | ORACLE | Missing | Blocker | PRs |
|---|---|---|---|---|---|---|
| 1 | Register tile `rt` | Partial | Yes | An addressable tile value with a layout (opaque tiles and `Private` recipes exist) | READY | 3-5 |
| 2 | Register tile layout and swap | Partial | Yes | Layout as a property of a value; a tile transpose/swap operation | REVIEW | with #1 |
| 3 | Register vectors `rv` | No | No | A vector value type (a recipe over locals runs: `tk_3_register_vector_broadcast_down_a_tile`) | READY | with #1 |
| 6 | Subtile views | Partial | Yes | A non-owning view value (recipe: `tk_6_subtile_at_a_data_dependent_unaligned_origin`) | READY | with #1 |
| 8 | Complex tiles | Partial | Partial | Complex tile or element operations on `Complex64/128` | READY | 2-3 |
| 9 | Global layout `gl` | Partial | Partial | A tensor-map descriptor bundle on a global buffer | REVIEW | with #22 |
| 12 | Scope on every op | Partial | Partial | `Collective` at `Warpgroup` scope; a passing test of a `Warpgroup` barrier | READY | 1 |
| 14 | Leader election | Partial | Yes | Any-active-lane election | REVIEW | 1 |
| 17 | wgmma operand legality | Partial | Yes | Integer, sparse and mixed-type variants and their rules | READY | 1 |
| 18 | Blackwell `tcgen05` | Partial | Yes | CTA pairs, A in tensor memory, block-scaled kinds | READY (CTA-pair part: REVIEW) | 2-3 |
| 19 | Block-scaled MMA | Partial | Yes | The `tcgen05` block-scaled form (SA/SB in tensor memory) | READY | 1 |
| 20 | Complex MMA | No | No | A complex MMA atom or statement | READY | with #8 |
| 22 | TMA tensor load | Partial | Yes | Descriptor operand, tile coordinates, axis, cache policy | REVIEW | 2-3 |
| 23 | TMA store and reduce-stores | Partial | Partial | Async store direction with commit/wait | REVIEW | 1-2 |
| 24 | TMA prefetch hint | No | No | A prefetch statement | REVIEW | 1 |
| 25 | OOB zero-fill of a tile load | Partial | Yes | Zero-fill tied to a tensor-map load | REVIEW | with #22 |
| 26 | TMA multicast, remote arrive | Partial | Yes | Multicast mask; an mbarrier in a peer block | REVIEW | 1 |
| 35 | Per-row vector broadcast operand | Partial | Yes | Plan-layer multi-input form | LANE (KISS, Fuel) | 1-2 |
| 38 | convert / swap_layout / transpose | Partial | Yes | A tile-level layout conversion operation | REVIEW | with #1 |
| 39 | Tile-granular moves | Partial | Yes | Moves in a stated fragment layout (`TileLoad`/`TileStore` are opaque) | READY | with #1 |
| 40 | Tensor memory <-> register | Partial | Yes | `tcgen05.st`, other load shapes, load wait | READY | with #18 |
| 42 | LCSF pipeline template | Partial | Partial | Output-side stage ring and a persistent task loop in one conformance kernel | READY | 1 |
| 43 | LCF/LCSC, interpreter megakernel | No | No | A conformance kernel | READY | 1-2 |
| 44 | Persistent grid, SM-count launches | Partial | Partial | An SM-id/SM-count query; a persistent-loop run (`ScheduleSpec` states `Persistent`, the oracle ignores it) | REVIEW | 1 |
| 48 | TMA from peer / to multicast | Partial | Yes | The TMA forms | REVIEW | with #23 |
| 49 | Copy engines, IPC/VMM | No | No | Host runtime layer | OUTSCOPE | 0 |
| 54 | fp4 e2m1 packed | Partial | Yes | A packed store to global or shared memory (refused today) | READY | 1 |
| 58 | Hardware target rows | Partial | n/a | Target registry entries and emitters | LANE (Baracuda) | 0-1 |
| 59 | Register pinning, wave scheduling | No | No | The hints (`ScheduleSpec` has no such field) | REVIEW | 1-2 |

Blockers: READY 14 (1, 3, 6, 8, 12, 17, 18, 19, 20, 39, 40, 42, 43, 54); REVIEW 12 (2, 9, 14, 22, 23, 24, 25, 26, 38, 44, 48, 59); LANE 2 (35, 58); OUTSCOPE 1 (49); DECISION 0; TRIGGER 0. A consumer not asking is no longer counted as a blocker.

## Judgement calls

- Rows 5 and 7 score the allocation (with alignment, layout, alloc/dealloc) as enough, with no tile value type. A strict reading keeps both Partial (25 Yes, 25 Partial).
- Rows 1, 2, 3, 38, 39: closed on their recipe tests by the ruling of 2026-12-27 ([`../recipe-closures-2026-12-27.md`](../recipe-closures-2026-12-27.md)). The statuses below were measured under the earlier rule, which did not count a recipe.
- Row 16: Yes covers the operations the survey row names; fp16 accumulate, integer and sparse inputs are not modelled.
- Rows 13 and 27 keep their earlier lenient Yes.
- Test names and files were confirmed; most test bodies were not read.
