# Re-score of `docs/ir-union-surveys/slang.md` at `68131f94`

Method as `docs/ir-union-rescore.md`: read-only, nothing built or run. "Yes" means IR-yes and oracle-yes (a test executes it); each status rests on a code
symbol and a test name found by grep at the ref. Row numbering and row set (61) as in `rescore-2026-11-25/slang.md`. Test paths are under `crates/unpopped/tests/`.

| Ref | Yes | Partial | No | n/a | Total |
|---|---|---|---|---|---|
| `b21af35c` | 22 | 24 | 12 | 3 | 61 |
| `68131f94` | 30 | 18 | 10 | 3 | 61 |

Nine rows moved up (eight to Yes, one No to Partial). None moved down. The 22 earlier Yes rows were re-checked by test name (all found); bodies were not re-read.

## Changed rows

| # | Capability | Before -> now | Evidence (symbol ; test) |
|---|---|---|---|
| 10 | Tensor-shaped resources (runtime strides/rank) | Partial -> Yes | strides carried on the argument (`TypedBuffer::strides`), addressed by logical coordinates; `kernel_strided_gemm.rs::the_strided_gemm_matches_the_logical_reference_and_leaves_the_padding_alone`. Judgement call: runtime rank is not shown |
| 19 | Wave prefix | Partial -> Yes | `CollectiveKind::Scan` with `Max`/`Min`/`Prod`, lane 0 = identity; `kernel_collective.rs::an_exclusive_max_min_or_prod_scan_hands_lane_0_the_identity`; `kernel_wave_count_bits.rs::prefix_count_bits_is_the_exclusive_sum_over_lower_lanes` (the checker module comment still states the old restriction) |
| 26 | Cooperative-matrix clamp modes / tensor layout | Partial -> Yes | by composition; `kernel_c_recipes_tiled.rs::slang_26_clamp_modes_of_a_tensor_layout_load`. Judgement call: the Slang `TensorLayout` semantics are still UNVERIFIED |
| 31 | 64-bit atomics | Partial -> Yes | `kernel_atomic_wide.rs::every_integer_op_keeps_the_high_word_on_an_i64_cell`, `::..._on_a_u64_cell` |
| 34 | int8_t4_packed, dot4add | Partial -> Yes | composition over a `U32` word; `kernel_bit_idioms.rs::the_byte_dot_product_matches_the_cast_reference` |
| 38 | Integer bit ops | No -> Partial | `UnaryOp::{Popc,Clz,Brev}`; `kernel_bit_ops.rs::popc_clz_brev_match_the_per_bit_reference_at_every_width`. No count-trailing-zeros or bitfield test |
| 47 | Specialization constants | No -> Yes | `KernelFn::spec_consts`, `SpecConst`; `kernel_spec_const.rs::the_oracle_binds_the_default_not_the_launch_slot` |
| 51 | Rounding mode per op | Partial -> Yes | directed rounding now at F64, F16 and BF16; `numerics_f64_directed.rs::every_row_matches_the_independent_reference_bit_for_bit`, `numerics_half_directed.rs::every_row_matches_the_independent_reference`, `kernel_qualified_dtype.rs::half_kernels_take_a_rounding_mode_but_no_ftz_or_approx` |
| 53 | Math precision of MMA | Partial -> Yes | `AccumSpec::Fp8FastAccum`; `contraction_fp8_fast_accum.rs::the_policy_is_planned_and_evaluated_for_both_fp8_types` |

Evidence changed, status unchanged: 6 (pointer locals, `Stmt::SetPtr`, `Place::Ptr`; `kernel_ptr.rs::base_offset_and_select_reach_the_right_element`), 21 (`CollectiveKind::MatchAny`;
`kernel_collective.rs::match_any_gives_each_lane_the_mask_of_lanes_with_the_same_bits`), 25 (tile statements; `kernel_tile.rs`, `kernel_tile_shapes.rs`, `kernel_c_recipes_tiled.rs::slang_25_cooperative_matrix_map_transpose_reduce`),
29 (`AtomicOp::{Inc,Dec}`), 33 (packed locals run; `kernel_packed.rs`), 36 (local groups; `kernel_local_groups.rs`), 40 (`BinaryOp::{Ldexp,Hypot}`; `libm_members.rs`).

Note on row 37 (stays Yes): a global or shared `Store` of `F4E2M1` and `B1` is now refused by name; the row rests on loads and packing, which are unchanged.

## Rows not a full Yes at `68131f94` (28)

**Before taking a row:** a `DONE since` blocker means the missing piece landed on `main` after `68131f94`. The IR/Oracle columns and every count in this file are still those of `68131f94`; they are not re-scored. Other rows may be done too: search `main`'s tests and `CHANGELOG.md` first.

Blockers: READY, DECISION, TRIGGER, REVIEW, LANE, OUTSCOPE. "Waits for a consumer" is no longer a blocker by itself. Absence checks: grep of `crates/unpopped/src`
for `AtomicLoad|AtomicStore`, `Printf|ReadClock`, `autodiff|fwd_diff` finds nothing (control: the same tree yields the `AtomicRmw` and `AtomicCas` variants). PR counts are estimates.

| # | Capability | IR | Oracle | Missing | Blocker | PRs |
|---|---|---|---|---|---|---|
| 5 | Append/Consume buffer | Partial | Partial | a resource with a hidden counter (a fetch-add counter works) | DONE since: kernel_append_consume.rs | 1 |
| 6 | Pointers / buffer device address | Partial | Partial | pointer parameters, pointer in struct, pointer arrays, comparison | REVIEW | 2-3 |
| 8 | Textures / samplers | No | No | image operand, sample/load/query, filtering (`artifact.rs` has manifest kinds only) | READY | 3-4 |
| 9 | Bindless handles | No | No | handle type, descriptor heap, non-uniform marker | REVIEW | 1-2 |
| 11 | Coherence/cache qualifiers | Partial | Partial | no qualifier on `Load`/`Store` | REVIEW | 1 |
| 12 | Data layouts | Partial | n/a | std140/std430 derivation (`LayoutRule` is manifest only) | DONE since: `block_layout`, 0.80.1 | 0.3 |
| 21 | Ballot/vote/match | Partial | Partial | wide (4-word) ballot, lane-mask forms, multi-prefix queries | REVIEW | 0.5 |
| 22 | Clustered / multi-prefix | No | No | a cluster size on reduce/scan, or a test of the XOR-shuffle composition | READY | 0.1 |
| 25 | Cooperative matrix | Partial | Partial | FP8 (e4m3/e5m2) tile product (`TileMma` takes no FP8 operand); workgroup-scope matrix | READY | 1-2 |
| 27 | Cooperative vector | No | No | matrix-vector node, outer-product accumulate | READY | 2-3 |
| 29 | `Atomic<T>` | Partial | Partial | atomic load and store statements | REVIEW | 1 |
| 30 | Float atomics | Partial | Partial | float `Max`/`Min` refused (`kernel_atomic_rmw.rs::a_float_add_is_admitted_for_f32_and_f64_only_and_max_min_are_not`) | TRIGGER (ROADMAP U38a-2, census) | 1 |
| 33 | half/bf16/fp8, packHalf2x16 | Partial | Partial | no test packs two `F16` lanes into one `U32` | DONE since: kernel_union_idioms.rs | 0.1 |
| 35 | Vector and matrix types | Partial | Partial | 3 lanes, `dot`/`cross`/matrix `mul` | DONE since: kernel_vector_idioms.rs | 2-3 |
| 36 | Struct/array/Optional/enum values | Partial | Partial | nested aggregates, select of aggregates, aggregates in memory (ROADMAP U52 A1) | READY | 3-4 |
| 38 | Integer bit ops | Partial | Partial | count-trailing-zeros and bitfield extract/insert tests or nodes | DONE since: kernel_union_idioms.rs | 0.2 |
| 40 | Math functions | Partial | Partial | `frexp`, `lerp`, `saturate`, `modf` nodes or composition tests | DONE since: kernel_union_math.rs | 1 |
| 41 | Multi-result intrinsics | Partial | Partial | `sincos`/`modf`/`frexp` | DONE since: kernel_union_math.rs | with 40 |
| 45 | throws/try, discard, printf | No | No | trap and printf statements (ROADMAP U48) | DONE since: `Stmt::Trap`/`Print`, 0.81.0 | 1-2 |
| 46 | Link-time specialization | No | No | extern constants and types | OUTSCOPE (front end, D3) | 0 |
| 48 | Macros, constexpr, static const | Partial | n/a | front-end matter | OUTSCOPE (D3) | 0 |
| 49 | Autodiff | No | No | transformation crate (ROADMAP U54, scheduled last) | READY | 4-6 |
| 50 | Fast vs precise, per function | Partial | Partial | per-function mode (scored by design 2026-11-26) | LANE (KISS, ROADMAP I3) | 1 |
| 52 | NaN/Inf preservation mode | No | No | mode flag (same cut as 50) | LANE (KISS) | with 50 |
| 54 | Inline SPIR-V, capability atoms | Partial | Partial | target metadata; the oracle runs only a reference body | OUTSCOPE | 0 |
| 56 | Shader clock | Partial | Partial | a clock-read leaf (opaque extern only) | REVIEW | 0.5 |
| 57 | Vendor extensions, demote-to-helper | No | No | emitter metadata; graphics concept | OUTSCOPE | 0 |
| 61 | printf | No | No | as 45 | DONE since: `Stmt::Print`, 0.81.0 | with 45 |

Counts by blocker: READY 15, DECISION 0, TRIGGER 1, REVIEW 6, LANE 2, OUTSCOPE 4 (total 28).
