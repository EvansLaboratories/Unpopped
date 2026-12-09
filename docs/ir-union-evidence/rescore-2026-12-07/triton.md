# Re-score: Triton (`docs/ir-union-surveys/triton.md`) at `68131f94`

Counts (Yes / Partial / No / n-a = total):

| Ref | Yes | Partial | No | n-a | Total |
|---|---|---|---|---|---|
| b21af35c | 24 | 29 | 16 | 1 | 70 |
| 68131f94 | **31** | **28** | **10** | 1 | 70 |

Rows up: 11 (3, 5, 15, 17, 26, 39, 40, 45, 49, 50, 52). Rows down: none.

Method and row numbering as in the 2026-11-25 file. Yes needs IR = Yes and ORACLE = a test runs it. Nothing was built or run: "exists" means the symbol or test name is in the tree at 68131f94. Test paths below are under `crates/unpopped/tests/` unless stated. The test names cited for the earlier Yes rows were grepped again and all exist (agreement tests in `unpopped-cpu-c` were checked by file name).

## 1. Changed rows

| # | Capability | b21af35c -> 68131f94 | Evidence (symbol ; test) |
|---|---|---|---|
| 3 | `constexpr` / specialization | No -> **Partial** | `KernelFn::spec_consts`, `SpecConst` ; `kernel_spec_const.rs::the_oracle_binds_the_default_not_the_launch_slot`. No alignment auto-specialization or `noinline` |
| 5 | `tl.assume`, `multiple_of`, hints | No -> **Partial** | `Stmt::Assume` ; `kernel_assume.rs::a_false_fact_in_one_thread_is_assumption_violated`, `::multiple_of_is_an_assume_over_a_mask`. `max_contiguous`, `max_constancy`, `tt.annotate` are not there (ROADMAP U50b) |
| 15 | `tl.dot` incl. fp8 operands | Partial -> **Yes** | fp8 and integer `MmaAtom`s ; `mma_atoms_8bit.rs::the_fp8_atoms_place_and_run_including_a_different_type_for_b`, `::the_integer_k16_atoms_place_and_run`, `mma_atoms_fp8_k16.rs::the_fp8_k16_atoms_place_and_run` |
| 17 | `max_num_imprecise_acc` | No -> **Yes** | `AccumSpec::Fp8FastAccum { k_step, promote_every, mantissa_bits }` ; `contraction_fp8_fast_accum.rs::the_policy_is_planned_and_evaluated_for_both_fp8_types`, `oracle/accum_policy.rs::fp8_fast_accum_matches_an_integer_reference`. A stated policy, not a model of one chip |
| 26 | `where`, `maximum`/`minimum`, `swizzle2d` | Partial -> **Yes** | integer index arithmetic ; `kernel_c_recipes_triton.rs::triton_26_swizzle2d` (ragged last group, checked to be a permutation) |
| 39 | `tl.rand*`, Philox | No -> **Partial** | `U64` multiply, shift, XOR ; `kernel_philox.rs::the_kernel_matches_the_independent_reference_on_every_block`. No run of the uniform-float or normal conversions. The known-answer vectors are marked unverified in that file |
| 40 | `map_elementwise`, `packed_arith` | Partial -> **Yes** | packed locals and lane-wise operators ; `kernel_vector_access.rs::a_lane_wise_operator_over_packed_locals_evaluates`, `kernel_packed.rs::a_packed_local_reads_back_each_lane_as_written` |
| 45 | `num_stages` | Partial -> **Yes** | `ScheduleSpec::stages` on `KernelFn::schedule` ; `kernel_schedule_carrier.rs::the_oracle_ignores_a_schedule` (a hint); the pipeline itself runs (`kernel_pipeline_double_buffer.rs::the_pipeline_sums_every_tile`) |
| 49 | tile-size meta-parameters | No -> **Partial** | `ScheduleSpec::tile` (`TileHierarchy`) and `SpecConst` ; tests as for rows 3 and 45. No config space or sweep |
| 50 | `swizzle2d` program-id order | No -> **Yes** | as row 26. The test maps a thread index, not `ExecId::BlockIdx`; the arithmetic is the same |
| 52 | shared buffers, memdesc views | Partial -> **Yes** | `AllocDecl::layout`, `Place::AllocRaw` ; `kernel_alloc_layout.rs::a_layout_permutes_storage_and_changes_no_result`, `kernel_alloc_raw_place.rs::a_raw_load_from_an_allocation_reads_the_named_bytes_at_the_named_width`. Scored under the ruling that views are `Place` arithmetic (`docs/ir-union-rulings.md` Q7) |

Judgement calls a reviewer may reverse: 26/50 and 52 count a recipe as support; 45 counts a hint the oracle ignores; 17 is a plan-layer policy; 3 and 49 move although specialization was earlier judged front-end.

Rows with new evidence and no status change:

| # | What landed | Why still not Yes |
|---|---|---|
| 2, 13 | `kernel_c_recipes_triton.rs` runs block shape ops and a register-tile gather as index arithmetic; `MemorySpace::Tile` with `TileLoad`/`TileMma` | the ruling is for a tile value type (board 500 Q1 A); no shape ops on it |
| 8 | pointer locals, `SetPtr`, `Place::Ptr` ; `kernel_ptr.rs::base_offset_and_select_reach_the_right_element` | no ptr<->int, no pointer parameters or pointer arrays |
| 18 | block-scaled atoms with fp4 and E8M0 scales ; `mma_atoms_blockscaled_run.rs::the_ue8m0_scaled_mxf4nvf4_atoms_run`, `::the_ue8m0_scaled_mxf8f6f4_atoms_run` | no bf16/fp16 operand forms, no unpacked `k_pack` |
| 19, 59 | operand layouts and swizzles, register A, fp8/fp4/tf32 inputs, f16 D, `Tcgen05Alloc`/`Dealloc` ; `kernel_wgmma.rs`, `kernel_tcgen05.rs` | see table 2 |
| 36 | fp4 as a cast endpoint and MMA operand ; `kernel_tcgen05.rs::fp4_tiles_filled_by_copy_unpack_give_the_reference_product` | a global or shared store of an fp4 element is refused |

## 2. Every row not a full Yes at 68131f94

**Before taking a row:** a `DONE since` blocker means the missing piece landed on `main` after `68131f94`. The IR/Oracle columns and every count in this file are still those of `68131f94`; they are not re-scored. Other rows may be done too: search `main`'s tests and `CHANGELOG.md` first.

Blockers: READY (work can start), DECISION, TRIGGER, REVIEW, LANE, OUTSCOPE. Waiting for a consumer is no longer a blocker, so no row is TRIGGER.

| # | Capability | IR | Oracle | Missing | Blocker | PRs |
|---|---|---|---|---|---|---|
| 2 | block tensors and shape ops | Partial | Yes | shape ops on a tile value | READY | 4-8 |
| 3 | constexpr / specialization | Partial | Yes | alignment auto-specialization, `noinline` | OUTSCOPE | 0 |
| 5 | assume and value hints | Partial | Yes | `max_contiguous`, `max_constancy`, `annotate` | READY (U50b) | 1 |
| 8 | pointer tensors | Partial | Yes | ptr<->int, pointer parameters and arrays | REVIEW | 1-2 |
| 9 | cache modifier, eviction, volatile | Partial | Partial | hints on ordinary loads, `.cv`, eviction, volatile | REVIEW | 1 |
| 10 | block pointers, `advance` | No | No | a test of a block view with order and advance as `Place` arithmetic (or a view form) | DONE since: kernel_union_idioms.rs | 0.3 |
| 11 | tensor descriptors | No | No | descriptor operand, tile-offset load/store, padding | REVIEW | 3-5 |
| 12 | descriptor gather/scatter/atomics/reduce | No | No | row gather/scatter, reducing store | REVIEW | with 11 |
| 13 | gather over a register tile | Partial | Yes | gather on a tile value | READY | with 2 |
| 14 | global scratch | No | No | a declarable global scratch (`kernel_exec.rs::a_global_allocation_is_refused`) | DONE since: kernel_global_scratch.rs | 1 |
| 16 | `input_precision` incl. bf16x6 | Partial | Yes | `bf16x6` (0 hits; control `Bf16x3` present) | DONE since: `AccumSpec::Bf16x6`, 0.78.0 | 0.3 |
| 18 | `dot_scaled` | Partial | Yes | bf16/fp16 operand forms, unpacked `k_pack` | READY | 0.5 |
| 19 | wgmma / tcgen05 / tensor memory | Partial | Yes | block-scaled and sparse tcgen05, tensor-memory A, CTA pairs, transposed tcgen05 | READY | 2-3 |
| 24 | sort on a dim | Partial | Partial | a sort axis other than last | DONE since: kernel_row_sort_other_axis.rs | 1 |
| 29 | atomic load/store/poll | Partial | Partial | `AtomicLoad`/`AtomicStore`/poll with timeout (0 hits; control `AtomicCas`) | REVIEW | 1 |
| 30 | descriptor atomics and reduce | No | No | reducing store through a descriptor | REVIEW | with 11 |
| 31 | programmatic dependent launch | Yes | Partial | a two-launch oracle that checks cross-grid ordering | DONE since: `run_dependent_launch`, 0.79.1 | 1-2 |
| 35 | fp8 family | Partial | Yes | `float8e4b15` (no `B15` element; control `Fp8E5M2`) | READY | 1 |
| 36 | fp4 packed pair | Partial | Yes | storing the packed pair from a kernel | DONE since: kernel_fp4_pair_store.rs | 1 |
| 39 | random numbers | Yes | Partial | uniform-float and normal conversion runs | DONE since: kernel_philox_floats.rs | 0.3 |
| 43 | loop attributes | Partial | Yes | `num_stages` per loop, `flatten`, `disallow_acc_multi_buffer`, `warp_specialize`, `disable_licm` | READY | 1 |
| 44 | `num_warps` | Partial | Yes | only the name; block size fixes it | OUTSCOPE | 0 |
| 47 | `maxnreg` | No | No | an IR input (`KernelInterface::max_regs` is emitter output) | OUTSCOPE | 0 |
| 48 | autotune, heuristics | No | n-a | config space | OUTSCOPE | 0 |
| 49 | tile-size meta-parameters | Partial | n-a | config space and sweep | OUTSCOPE | 0 |
| 51 | persistent kernels, stream-K, CLC | Partial | Partial | a persistent tile scheduler run, stream-K, CLC | REVIEW | 1 |
| 56 | TMA | Partial | Yes | tensor-map copy, gather/scatter/reduce, store wait, tensormap | REVIEW | with 11 |
| 57 | mbarrier | Partial | Yes | invalidate, init fence, copy-arrive, cluster arrive (no `MbarInval`; control `MbarInit`) | REVIEW | 1 |
| 58 | warp specialization | Partial | Yes | per-partition warps and registers, a region node | REVIEW | 1-2 |
| 59 | tensor memory | Partial | Yes | `st`, `cp`, `shift`, subslice, other load shapes (`cp` also waits on a source read, U61) | READY | with 19 |
| 60 | clusters / multi-CTA | Partial | Yes | multicast TMA, CLC | REVIEW | 1 |
| 61 | layouts, `convert_layout` | Partial | n-a | a conversion op | OUTSCOPE | 0 |
| 63 | AMD buffer ops, data mover | No | No | backend-specific | OUTSCOPE | 0 |
| 65 | inline asm with memory operands | Partial | Partial | memory operands (`Stmt::ExternCall` takes scalars only) | DECISION (views ruling Q7) | 1 |
| 67 | device print / assert | No | No | print and assert statements | DONE since: `Stmt::Trap`/`Print`, 0.81.0 | 1 |
| 68 | backends | Partial | n-a | Intel and CPU unverified | OUTSCOPE | 0 |
| 69 | Proton | No | n-a | profiling | OUTSCOPE | 0 |
| 70 | `language.extra`, `target_info` | Partial | Yes | compile-time target query | OUTSCOPE | 0 |

| Blocker | Rows | Count |
|---|---|---|
| READY | 2, 5, 10, 13, 14, 16, 18, 19, 24, 31, 35, 36, 39, 43, 59, 67 | 16 |
| REVIEW | 8, 9, 11, 12, 29, 30, 51, 56, 57, 58, 60 | 11 |
| OUTSCOPE | 3, 44, 47, 48, 49, 61, 63, 68, 69, 70 | 10 |
| DECISION | 65 | 1 |
| TRIGGER, LANE | none | 0 |

PR estimates are guesses from the size of similar landed slices.
