# Re-score of CUDA C++ (`docs/ir-union-surveys/cuda.md`) at 68131f94

Same 95 rows and numbering as the 2026-11-25 file. A row is Yes only when IR = Yes and ORACLE = Yes. Nothing was built or run: evidence is a code symbol plus a test name grepped at 68131f944d51828bfcd0aef5748964b26e79551f.

| Ref | Yes | Partial | No | n/a | Total |
|---|---|---|---|---|---|
| b21af35c | 30 | 51 | 14 | 0 | 95 |
| 68131f94 | **47** | **39** | **9** | 0 | 95 |

Rows changed: 18, all up (17 to Yes, 1 No to Partial). No row moved down. The 30 rows that were Yes at b21af35c still have their test files and test functions (spot check of names, assertions not re-read). Since #619 a global or shared `Store` of `B1` is refused; row 66 stays Yes on loads, casts and tile/atom use.

Blockers of the 48 non-Yes rows: READY 21, REVIEW 16, OUTSCOPE 5, LANE 4, DECISION 1, TRIGGER 1. "Waits for a consumer" is no longer counted as a blocker (2026-11-26 re-disposition).

## Changed rows

| # | Capability | b21af35c -> 68131f94 | Evidence (symbol ; test) |
|---|---|---|---|
| 4 | `__constant__`, `__grid_constant__` | Partial -> Yes | `AllocDecl::init`, `ParamKind::Struct` ; `kernel_alloc_init.rs::a_constant_table_is_read_by_every_block_and_a_private_one_by_every_thread`, `kernel_struct_param.rs::a_kernel_reads_each_field_as_its_local` |
| 11 | thread-block clusters | Partial -> Yes | `ExecId::{ClusterCtaRank,ClusterCtaId,ClusterDim}` ; `kernel_cluster_ids.rs::the_cluster_ctaid_is_the_block_index_modulo_the_cluster_on_each_axis`, `kernel_cluster.rs::a_cluster_barrier_makes_the_partials_of_a_cluster_visible_inside_it` |
| 13 | persistent kernels, tile schedulers, stream-K | No -> Partial (Partial / No) | `schedule.rs::WorkDivision::{Persistent,StreamK}` as a carrier with no run-time meaning ; `schedule_check.rs`. No tile-scheduler loop kernel (grep `persistent` in tests finds only schedule checks and comments) |
| 17 | dynamic parallelism | No -> Yes | `Stmt::LaunchGrid`, `LaunchStream` ; `kernel_launch_grid.rs::a_child_sees_what_the_parent_wrote_and_runs_after_the_parent_grid`. Named streams and events not built |
| 36 | `wmma` fragments | Partial -> Yes | `Stmt::TileMma`, `MemorySpace::Tile` ; `kernel_tile_shapes.rs::wmma_f16_shapes_run_as_tiles`, `kernel_tile_int.rs::the_wmma_integer_shapes_match_a_hand_product`, `kernel_tile_tf32.rs::the_m16n16k8_form_matches_a_hand_product`, `kernel_tile_b1.rs::the_m8n8k128_form_counts_the_combined_bits_and_adds_c` |
| 37 | `mma.sync` | Partial -> Yes | `MmaAtom::nvidia_*` (see `docs/mma-atom-coverage.md`) ; `mma_atoms_sm80.rs`, `mma_atoms_8bit.rs`, `mma_atoms_int4.rs::the_int4_atoms_run_in_the_oracle`, `mma_atoms_f8_pairs.rs`. Judgement: f16 accumulate over f16 m16n8 has no named constructor or test (`MmaAtom::new` states it) |
| 49 | swizzle modes | Partial -> Yes | `AllocLayout::swizzle`, `OperandLayout::Canonical{swizzle}` ; `kernel_alloc_layout.rs::the_layout_is_observable_through_alloc_raw_at_the_physical_byte`, `kernel_wgmma.rs::every_fragment_value_is_the_reference_product_under_each_swizzled_layout` |
| 50 | vectorized access | Partial -> Yes | packed locals, vector `Load`/`Store` ; `kernel_vector_access.rs::a_vector_load_reads_consecutive_elements_in_lane_order`, `::a_vector_store_writes_all_the_lanes_in_one_access` |
| 59 | `half2`/`float4` | Partial -> Yes | `LocalDecl::packed` ; `kernel_packed.rs::a_packed_local_reads_back_each_lane_as_written`, `::a_lane_wise_operator_applies_to_the_same_lane` |
| 60 | fp8 e4m3/e5m2/e8m0 | Partial -> Yes | E8M0 decode ; `e8m0_scale_decode.rs::every_code_decodes_to_two_to_the_code_minus_127_and_ff_is_nan`, `mma_atoms_blockscaled_run.rs::the_ue8m0_scaled_mxf8f6f4_atoms_run` |
| 64 | `__float128` | No -> Yes | `ElementKind::F128` ; `kernel_f128.rs::add_sub_mul_div_run_through_a_kernel_against_the_independent_reference` |
| 65 | 128-bit integers and atomics | No -> Yes | `ElementKind::{I128,U128}` ; `kernel_wide_int.rs::the_128_bit_arithmetic_matches_rusts_integers`, `kernel_atomic_128.rs::a_compare_and_swap_compares_all_128_bits_and_returns_the_old_value` |
| 69 | CAS/Exch/bit/Inc/Dec atomics | Partial -> Yes | `AtomicOp::{Inc,Dec}` ; `kernel_atomic_incdec.rs::inc_and_dec_wrap_as_cuda_defines` |
| 75 | recursion, calls, templates | Partial -> Yes | `KernelFn::max_depth` ; `kernel_bounded_recursion.rs::a_bounded_self_recursion_runs_and_traps_one_past_its_bound`. Templates and `constexpr` are front-end |
| 78 | multi-stage pipelining | Partial -> Yes | `ScheduleSpec::stages` plus the recipe ; `kernel_pipeline_double_buffer.rs::the_pipeline_sums_every_tile`, `kernel_schedule_carrier.rs::the_oracle_ignores_a_schedule`. Judgement: a declared parameter with no run-time meaning, scored as the unroll hint is |
| 80 | tile shape hierarchy | No -> Yes | `schedule.rs::TileHierarchy` ; `schedule_check.rs::a_tile_level_must_divide_the_one_above_and_the_control_passes`, `kernel_schedule_carrier.rs::the_oracle_ignores_a_schedule`. Same judgement as 78; a strict reader keeps it Partial |
| 83 | rounding-mode intrinsics | Partial -> Yes | `Qualified` at F64 and half ; `kernel_qualified_dtype.rs::an_f64_directed_kernel_rounds_in_the_stated_direction`, `numerics_half_directed.rs::every_row_matches_the_independent_reference` |
| 95 | shared-memory limits | Partial -> Yes | `kernel_interface.rs::{shared_bytes,check_shared_size}` ; `tests/kernel_interface.rs::shared_bytes_sums_static_and_dynamic_allocations_and_skips_other_spaces` and the `check_shared_size` assertions there. `check_kernel` does not call it |

## Rows not a full Yes (48)

PR = estimated PRs; estimates are guesses. "Absent" means grepped at the ref with no hit while a neighbouring symbol in the same file was found.

| # | Capability | IR | ORACLE | Missing | Blocker | PR |
|---|---|---|---|---|---|---|
| 1 | global pointers, `__restrict__` | Partial | No | alias fact in the IR and a violation check (`restrict` appears only in a doc comment; control `BufferRole`) | READY | 1 |
| 7 | tensor memory | Partial | Yes | `st`, `cp` (design waits on a source reading), shift, other `ld` shapes (alloc/dealloc now built) | READY | 2 |
| 8 | managed/unified memory | No | n-a | host allocation attribute | OUTSCOPE | 0 |
| 9 | cache policy / L2 | Partial | Yes | `createpolicy`, `prefetch`, hints on load/store (control `CacheHint`) | READY | 1 |
| 13 | persistent kernels, stream-K, CLC | Partial | No | scheduler loop kernel, stream-K division, launch control | REVIEW | 1-2 |
| 14 | `__launch_bounds__`, `__maxnreg__` | Partial | n-a | interface data only (a candidate to rescore Yes by ruling) | OUTSCOPE | 0 |
| 15 | `setmaxnreg` | No | n-a | register reallocation statement or hint | REVIEW | 1 |
| 16 | programmatic dependent launch | Partial | Partial | cross-grid rule; host-side edge | OUTSCOPE | 0 |
| 20 | `__syncwarp(mask)` | Partial | Yes | lane mask on the barrier | REVIEW | 1 |
| 21 | mbarrier | Partial | Yes | arrive_and_drop, try_wait (absent; control `MbarArrive`), completion function | READY | 1 |
| 24 | fences | Partial | Yes | `tcgen05.fence`, tensormap proxy, one-directional proxy fences | READY | 1-2 |
| 25 | async groups | Partial | Yes | bulk commit/wait groups | READY | 1 |
| 26 | `cuda::pipeline` object | Partial | Yes | roles, scope, quit (stage count is declared; control flow is a recipe by ruling) | DECISION | 1 |
| 27 | memory sync domains | No | n-a | launch attribute | OUTSCOPE | 0 |
| 29 | vote/ballot/activemask/match | Partial | Yes | `__activemask`, `match_all` (control `VoteKind::Ballot`) | REVIEW | 1 |
| 31 | group partitions | Partial | Yes | labeled, binary, tiled partitions | REVIEW | 2 |
| 34 | `invoke_one`, `elect.sync` | No | n-a | elect predicate | REVIEW | 1 |
| 35 | block reduce/scan/sort | Partial | Yes | block sort | READY | 1 |
| 38 | `mma.sp` | Partial | Yes | PTX sparse lane tables, ordered metadata (needs a second source) | TRIGGER | 1 |
| 39 | `ldmatrix`/`stmatrix`/`movmatrix` | Partial | Yes | `movmatrix` (control `MatrixLoad`); padded forms await a stated source | READY | 1 |
| 40 | `wgmma` | Partial | Yes | sparse, f16 accumulate, mixed fp8 pairs, `wgmma.fence` (descriptor layouts, swizzle, register A, fp8, tf32 now run) | READY | 2 |
| 41 | `tcgen05.mma` | Partial | Yes | `.sp`, `.ws`, TMEM-A, two-block form, block-scaled and int8 kinds | READY | 3 |
| 42 | block-scaled MMA | Partial | Yes | `mxf4` kind, `scale_vec` selectors, tensor-memory block scaling (two `mma.sync` forms now run) | READY | 2 |
| 44 | higher-rank/mixed-dtype contraction | Partial | Yes | source C and compute dtype in the plan layer; waits on the KISS schema | LANE | 2 |
| 46 | bulk and tensor copies | Partial | Yes | tensor-map copy, prefetch, reduce-copy, shared-to-global | REVIEW | 2 |
| 47 | multicast / cluster copies | No | n-a | multicast mask, shared-to-cluster copy | REVIEW | 1 |
| 48 | tensor maps | No | n-a | descriptor object, encode, replace (control `CopyBulk`) | REVIEW | 2 |
| 51 | `red.async`, `multimem`, `st.async` | Partial | Yes | `red.async`, `st.async` | REVIEW | 1-2 |
| 54 | hierarchical layouts | Partial | Yes | `View::Layout` over nested layouts is still declined (`view_layout_oracle.rs`) | READY | 1 |
| 55 | operand major-ness | Partial | Yes | carry it on the plan-layer contraction type | READY | 1 |
| 56 | interleaved layouts, nibble order | Partial | Yes | named layouts (a recipe kernel exists, `kernel_interleaved.rs`) | LANE | 1 |
| 61 | fp6 | Partial | Yes | packed 6-bit buffer layout (8-bit container runs, `f6_storage.rs`) | LANE | 1 |
| 62 | fp4 / NVFP4 | Partial | Partial | global store of packed fp4 is refused; second-source check of the scale pairing | LANE | 1 |
| 70 | `cuda::atomic` load/store | Partial | Yes | atomic load and store statements (control `AtomicRmw`) | READY | 1 |
| 72 | fp32 atomic denormal flush | No | n-a | numerics flag | READY | 1 |
| 76 | pointer arithmetic, aliasing | Partial | Yes | pointers stored in memory or passed on, alias analysis (`Place::Ptr` locals now run, `kernel_ptr.rs`, `kernel_gemm_ptr_array.rs`) | REVIEW | 2 |
| 77 | `#pragma unroll`, `__noinline__` | Partial | Yes | `__noinline__` (control `Unroll`) | READY | 1 |
| 79 | warp specialization | Partial | Yes | `setmaxnreg`, role node | REVIEW | with 15 |
| 81 | split-K / stream-K | Partial | Yes | stream-K division, plan `k_split` axis (`WorkDivision::SplitK` and `kernel_splitk_conv.rs` exist) | REVIEW | 2 |
| 82 | fast-math bundle | Partial | Yes | kernel-wide mode | READY | 1 |
| 85 | approximate transcendentals | Partial | Yes | approximate sine and tangent forms | REVIEW | 1 |
| 86 | ULP bounds | Partial | Partial | bound attached to the node (F64 tier now built) | REVIEW | 1 |
| 87 | `cvt` | Partial | Yes | `cvt.pack` | READY | 1 |
| 88 | bit and integer intrinsics | Partial | Yes | `dp4a`, `lop3`, `prmt`, funnel shift, DPX (popc/clz/brev built, `kernel_bit_ops.rs`) | READY | 2 |
| 90 | special registers | Partial | Yes | `%smid`, clocks | REVIEW | 1 |
| 91 | `__nanosleep`, `clock()` | No | n-a | timing statements | READY | 1 |
| 92 | graphs, streams, events | Partial | Yes | host runtime | OUTSCOPE | 0 |
| 93 | `printf`, `assert`, `trap` | No | n-a | device effect statements | READY | with 91 |

Stale doc comments seen, no status effect: `kernel.rs` on `Swizzle` says only `None` is built, and on `Wgmma` lists register A, 8-bit and tf32 inputs as not modelled; tests run all of these.
