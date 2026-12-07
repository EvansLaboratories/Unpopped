# CUTLASS (`docs/ir-union-surveys/cutlass.md`) re-scored at 68131f94

| Ref | Yes | Partial | No | n/a | Rows |
|---|---|---|---|---|---|
| b21af35c | 26 | 44 | 24 | 2 | 96 |
| 68131f94 | 43 | 38 | 13 | 2 | 96 |

Status changes: 25 up (17 to Yes, 8 No to Partial), 0 down. Row numbering and row set are those of the 2026-11-25 measurement; n/a rows are 90 and 95.

Method: nothing was built or run. A Yes needs IR and oracle both Yes, from a symbol and a test name read at 68131f94; the "(kernel layer)" convention of the earlier measurements is kept. For new tests the module doc and test names were read, not every body. Of the 26 earlier Yes rows, no test file or test function they rest on was removed in b21af35c..68131f94 (the diff of removed files and functions was read; the named files checked exist); none moved down.

Test paths are under `crates/unpopped/tests/` unless stated.

## Changed rows

| # | Capability | b21af35c -> 68131f94 | IR / oracle | Evidence |
|---|---|---|---|---|
| 4 | Multiple contracted K axes | No -> **Partial** | Partial / No | `ContractionRoles::with_k_more_axes` (unpopped-vocab); `contraction_two_k.rs::a_two_k_cell_derives_a_key_but_the_plan_gate_refuses_two_contracted_k_by_name`. Only the key half; nothing runs two K axes |
| 6 | Interleaved layouts | No -> **Yes** | Yes / Yes | `kernel_interleaved.rs::the_interleaved_gemm_matches_the_logical_reference_on_every_corpus`, `::the_nc4hw4_conv_matches_the_logical_reference_including_a_nan_channel` (kernel layer) |
| 13 | Gather/scatter GEMM | Partial -> **Yes** | Yes / Yes | `kernel_gather_gemm.rs::the_gather_scatter_gemm_matches_the_scatter_reference_on_every_corpus` |
| 17 | Mixed-input scale modes | Partial -> **Yes** | Yes / Yes | `kernel_mixed_input.rs::every_weight_scale_activation_combination_matches_the_dequantize_first_reference` (F16/Bf16/F32 scales, with and without zero point; tested at group size 4) |
| 21 | NVFP4 | No -> **Partial** | Partial / Partial | `MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32`; `mma_atoms_blockscaled_run.rs::the_ue4m3_scaled_mxf4nvf4_atom_runs`. No NVFP4 GEMM kernel beyond the atom |
| 22 | Scale-factor layout (512B block) | No -> **Yes** | Yes / Yes | `kernel_block_scaled.rs::the_block_scaled_gemm_matches_the_logical_reference_on_every_corpus` (one 128x4 atom; tiling of atoms not run) |
| 27 | Emulated FP32 (bf16x3/x9, 3xTF32) | Partial -> **Yes** | Yes / Yes | `kernel_bf16x9.rs::the_nine_term_gemm_matches_the_bitwise_reference_on_every_corpus`; `AccumSpec::{Bf16x3,Tf32x3}` with `contraction_accum_policy.rs` |
| 28 | Binary (b1 popc) GEMM | Partial -> **Yes** | Yes / Yes | `MmaAtom::nvidia_m16n8k256_b1_s32`, `UnaryOp::Popc`; `mma_atoms_b1.rs::the_m16n8k256_b1_atoms_place_and_run`, `::the_two_bit_operations_differ_and_the_flag_is_checked` |
| 35 | Row/Col/Scalar broadcast in epilogue | Partial -> **Yes** | Yes / Yes | `kernel_gemm_evt_tree.rs::the_tree_epilogue_matches_the_host_loop`, `::the_tree_mutants_fail_by_value` (row bias and column scale, kernel layer) |
| 41 | Epilogue tile / schedule | No -> **Partial** | Partial / Partial | `schedule::EpilogueSchedule`; `schedule_check.rs::the_epilogue_subtile_must_divide_the_tile`. Checked vocabulary; the oracle ignores a schedule |
| 46 | 1D/3D, grouped, depthwise, dilation, padding | Partial -> **Yes** | Yes / Yes | `kernel_conv_3d.rs::the_3d_convolution_matches_the_scatter_reference`; `kernel_conv_grouped.rs::the_grouped_and_depthwise_convolutions_match_the_scatter_reference`; 1-D `kernel_splitk_conv.rs` |
| 47 | NHWC, NCxHWx | Partial -> **Yes** | Yes / Yes | `kernel_interleaved.rs::the_nc4hw4_conv_matches_the_logical_reference_including_a_nan_channel`; NHWC `kernel_conv_implicit_gemm.rs` |
| 48 | Transposed conv / output padding | Partial -> **Yes** | Yes / Yes | `kernel_conv_grouped.rs::the_transposed_convolution_matches_the_scatter_reference_including_output_padding` |
| 50 | Conv with stream-K / split-K | No -> **Partial** | Partial / Partial | `kernel_splitk_conv.rs::the_split_k_conv_matches_the_plain_conv_on_every_corpus` (serial reduction only) |
| 52 | Tile / warp / instruction shape | No -> **Partial** | Yes / Partial | `schedule::TileHierarchy`, `KernelFn::schedule`; `schedule_check.rs::a_tile_level_must_divide_the_one_above_and_the_control_passes`, `kernel_schedule_carrier.rs::the_oracle_ignores_a_schedule` |
| 55 | Persistent kernel with work-tile scheduler | No -> **Partial** | Partial / No | `WorkDivision::Persistent` (checked in `schedule_check.rs`); `run_launch_scheduled` exists. No persistent work-tile kernel (grep `work.?tile` in tests: no kernel; `ScheduleSpec` is found by the same search set) |
| 56 | CTA rasterization / swizzle | No -> **Partial** | Yes / Partial | `kernel_raster_group.rs::the_mapping_matches_the_nested_loop_order` (grouped rasterization; swizzled order not run) |
| 66 | Swizzled shared tiles | Partial -> **Yes** | Yes / Yes | `kernel_swizzle_tile.rs::the_swizzled_transpose_matches_a_plain_transpose_on_every_corpus` |
| 72 | FP8 fast accumulate | No -> **Yes** | Yes / Yes | `AccumSpec::Fp8FastAccum`; `contraction_fp8_fast_accum.rs::the_policy_is_planned_and_evaluated_for_both_fp8_types` (a stated software policy, not a hardware claim) |
| 76 | tf32 operand | Partial -> **Yes** | Yes / Yes | `MmaAtom::with_tf32_inputs`; `kernel_tile_tf32.rs::the_m16n16k8_form_matches_a_hand_product`, `kernel_mma.rs::the_tf32_atom_rounds_its_operands_and_places_fragments_by_the_ptx_tables` (ruled: no tf32 ElementKind) |
| 78 | fp6, fp4 | Partial -> **Yes** | Yes / Yes | `f6_storage.rs::every_code_of_each_6_bit_format_round_trips_through_a_private_fragment`; `mma_atoms_8bit.rs::the_fp6_and_fp4_k32_atoms_run` |
| 79 | ue4m3, ue5m3 scales | No -> **Partial** | Partial / Partial | `kernel_ue4m3_storage.rs::every_code_reads_through_a_cast_and_a_doubled_value_is_stored_back`. `UE5M3`: 0 hits in src (control: `F8UE4M3` hits) |
| 83 | Packed vector math | Partial -> **Yes** | Yes / Yes | `kernel_packed.rs::a_packed_local_reads_back_each_lane_as_written`; `kernel_vector_access.rs::a_lane_wise_operator_over_packed_locals_evaluates`; `unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs::vector_access_and_lane_wise_arithmetic_agree_at_4_8_and_16_lanes` (plan layer still declines packed bodies) |
| 92 | Attention incl. MLA/GQA | Partial -> **Yes** | Yes / Yes | `kernel_attention_gqa_mla.rs::the_gqa_kernel_matches_the_grouped_reference_on_every_corpus`, `::the_mla_absorbed_kernel_matches_the_expanded_reference` (backward and paged already tested) |
| 93 | SSD / linear-attention scans | Partial -> **Yes** | Yes / Yes | `kernel_ssd_scan.rs::the_oracle_run_equals_the_sequential_recurrence_at_block_scope` |

## Same status, evidence changed

| # | Note |
|---|---|
| 12 | `Place::Ptr` and pointer locals now exist (`kernel_ptr.rs::base_offset_and_select_reach_the_right_element`), `kernel_gemm_ptr_array.rs::the_pointer_array_gemm_matches_the_host_loop_byte_for_byte` (offsets). A host-built array of addresses is still not expressible |
| 54 | A `ScheduleSpec` vocabulary exists; it has no CpAsync/Tma/Pingpong/Cooperative selector |
| 67 | `Stmt::Tcgen05Alloc`/`Dealloc`/`RelinquishPermit` (`kernel_tcgen05.rs::tensor_memory_used_without_an_allocation_traps`) and `CopyUnpack` are new |
| 70 | Wgmma gained fp8, tf32, register A and layouts; tcgen05 gained fp8/fp4/tf32; many `mma.sync` atoms and tile (WMMA-shape) products added |
| 88 | `kernel_mbar_ring.rs::the_ring_delivers_every_item_in_order_on_every_corpus` closes the multi-stage ring; the tensor-map stage remains |

## Every row not a full Yes at 68131f94 (51 rows)

| # | Capability | IR | Oracle | Missing | Blocker | PRs |
|---|---|---|---|---|---|---|
| 3 | Multiple batch / nested modes | No | No | nested/multiple Batch modes run by nothing (key of one product batch only); plan layer | LANE | 1 |
| 4 | Multiple contracted K axes | Partial | No | plan gate refuses two K; no kernel-layer two-K test | LANE | 1 |
| 5 | Operand layouts N/T | Partial | Partial | transposed C/D; plan-layer major-ness | LANE | 1 |
| 7 | Strides / alignment contract | Partial | Partial | operand alignment precondition and 16-byte stride rule (strides themselves run: `kernel_strided_gemm.rs`) | READY | 1 |
| 9 | Stream-K | Partial | Partial | work division of one tile between blocks | REVIEW | 1-2 |
| 12 | Pointer-array batched GEMM | Partial | Partial | host-built per-batch pointer array | REVIEW | 1-2 |
| 14 | GEMV / small-M | Partial | Partial | small-M conformance kernel with its schedule | READY | 1 |
| 15 | Structured BLAS3 operands | No | No | triangular/symmetric/Hermitian operands | LANE | 2-3 |
| 16 | Mixed-input GEMM | Partial | Partial | int2 weights; fp8 activations | READY | 1 |
| 18 | LUT int4 to fp8 | No | No | LUT re-encoding kernel | READY | 1 |
| 19 | Register-reorder pack layout | No | No | reordering kernel | READY | with 18 |
| 20 | Block-scaled MX GEMM | Partial | Partial | MX GEMM kernel beyond the atoms; MX tcgen05 kinds | READY | 2 |
| 21 | NVFP4 | Partial | Partial | NVFP4 GEMM kernel | READY | 1 |
| 23 | Epilogue-produced scale factors | No | No | scale-factor output | LANE | 1 |
| 24 | Blockwise-scaled FP8 GEMM | Partial | Partial | operands are FP8-valued F32; use the FP8 casts that now exist | READY | 1 |
| 25 | 2:4 sparse GEMM | Partial | Partial | PTX sparse constructor (needs a second lane-table source), compressor, newer forms | TRIGGER | 2 |
| 26 | Complex GEMM | Partial | Partial | cf64; complex 3xTF32 (cf32 and 3m run: `kernel_complex_gemm.rs`) | READY | 1 |
| 29 | Distributed GEMM | Partial | Partial | a GEMM across devices | READY | 1 |
| 31 | C/D of other dtype or layout | Partial | Partial | C of another layout (dtype half runs: `kernel_gemm_mixed_dtype.rs`) | LANE | 1 |
| 38 | TopK / softmax over N in epilogue | Partial | Partial | TopK epilogue | LANE | 2 |
| 39 | EVT DAG visitor | Partial | Partial | a traversal API (not IR) | OUTSCOPE | 0 |
| 40 | Fused amax / FP8 output scale | Partial | Partial | FP8 amax and output-scale kernel | READY | 1 |
| 41 | Epilogue tile / schedule | Partial | Partial | store mode choice; conformance kernel under a schedule | READY | 1 |
| 43 | Epilogue with RNG/dropout | Yes | Partial | dropout epilogue kernel (Philox runs: `kernel_philox.rs`) | READY | 1 |
| 49 | TMA im2col descriptors | No | No | descriptor copy with im2col mode | REVIEW | 1-2 |
| 50 | Conv stream-K / split-K | Partial | Partial | stream-K form | REVIEW | 1 |
| 51 | Conv fused epilogue | No | No | conv with bias/activation/per-channel scale | LANE | 1 |
| 52 | Tile / warp / instruction shape | Yes | Partial | conformance kernel that follows a stated hierarchy | READY | 1 |
| 53 | Stage count / smem carveout | Yes | Partial | pipeline kernel parameterised by the stated stages | READY | with 52 |
| 54 | Kernel schedule kinds | Partial | Partial | kernel-schedule selector; pingpong/cooperative kernels; tensor-map stage (row 62) | READY | 1-2 |
| 55 | Persistent kernel | Partial | No | persistent work-tile loop on the scheduled oracle | READY | 1 |
| 56 | Rasterization / swizzle | Yes | Partial | swizzled block order kernel | READY | with 55 |
| 57 | Cluster launch control | No | No | work-request statement | REVIEW | 1 |
| 58 | Thread block clusters | Partial | Partial | preferred/fallback/dynamic cluster shape | READY | 1 |
| 59 | 2-SM UMMA | No | No | cta_group::2 | REVIEW | 1 |
| 60 | Warp specialization roles | Partial | Partial | register reallocation (setmaxnreg: 0 hits in src; control `Wgmma` hits); scheduler-warp role | REVIEW | 1 |
| 61 | Programmatic dependent launch | Yes | Partial | two-launch ordering in the oracle | READY | 1-2 |
| 62 | TMA tensor-map copies | Partial | Partial | tensor map, box, swizzle, store direction (`tensor_map`: 0 hits; control `CopyBulk` hits) | REVIEW | 3-4 |
| 63 | TMA multicast | No | No | multicast mask on a bulk copy | REVIEW | with 62 |
| 64 | TMA reduce-add, L2 prefetch | Partial | Partial | bulk reduce-add; bulk prefetch | REVIEW | with 62 |
| 67 | Tensor memory ops | Partial | Partial | st/cp/shift, other ld shapes, tensor-memory A | REVIEW | 2 |
| 70 | Tensor-core MMA instructions | Partial | Partial | wgmma int8 and sparse; tcgen05 block-scaled/sparse/int8; raw descriptors | REVIEW | 2-3 |
| 79 | ue4m3 / ue5m3 | Partial | Partial | UE5M3 element kind (breaking) | READY | 1 |
| 81 | int2 | No | No | element kind, cast, sub-byte load (`I2`: 0 hits in element.rs; control `I4` hits) | READY | 1-2 |
| 82 | complex f32/f64 | Partial | Partial | complex f64 kernel | READY | with 26 |
| 84 | Approximate transcendentals | Partial | Partial | approximate sin/tan forms (cos added) | READY | 1 |
| 87 | TiledMma / TiledCopy | Partial | Partial | tiled MMA and copy objects | READY | 2 |
| 88 | Pipelines | Partial | Partial | tensor-map pipeline stage | REVIEW | with 62 |
| 91 | DSL Block API, tracing | No | No | host/DSL tooling | OUTSCOPE | 0 |
| 94 | GEMM + reduction fusion | Partial | Partial | GEMM+layernorm kernel | READY | 1 |
| 96 | Target specifics | No | No | target tables, not IR | OUTSCOPE | 0 |

## Blockers

| Blocker | Rows | Which |
|---|---|---|
| READY | 26 | 7, 14, 16, 18, 19, 20, 21, 24, 26, 29, 40, 41, 43, 52, 53, 54, 55, 56, 58, 61, 79, 81, 82, 84, 87, 94 |
| DECISION | 0 | - |
| TRIGGER | 1 | 25 |
| REVIEW | 13 | 9, 12, 49, 50, 57, 59, 60, 62, 63, 64, 67, 70, 88 |
| LANE | 8 | 3, 4, 5, 15, 23, 31, 38, 51 |
| OUTSCOPE | 3 | 39, 91, 96 |

No row is coded DECISION: the schedule-language, fp4/fp6/MX scale, tf32 and fast-accumulate questions were all ruled. "Waits for a consumer" is not counted as a blocker (2026-11-26 re-disposition), so row 61 is READY. LANE rows wait on the KISS schema and Fuel planner for the plan-layer contraction; under the kernel-layer convention a conformance kernel could move several of them sooner. PR counts are rough estimates.
