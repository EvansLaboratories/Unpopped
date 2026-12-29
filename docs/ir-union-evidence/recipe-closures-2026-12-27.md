# Union rows closed by a recipe test (2026-12-27)

The rule (project owner, 2026-12-27): a row closes when its recipe has a test that fails on a mutant, its text names no other open part, and the closure is listed row by row with the test name. A recipe is a kernel written with statements the IR already has.

Each test below passed as written and failed when its main assertion was pointed at its own mutant kernel (run at `origin/main` `b71d2c05`; the mutant stays in the test as an `assert_ne!`). Test files are in `crates/unpopped/tests/`.

| Row | Test | Mutant |
|---|---|---|
| CuTe 22 | `kernel_c_recipes.rs::cute_22_slice_at_a_static_and_a_runtime_coordinate` | pins the other mode |
| CuTe 22 | `kernel_c_recipes.rs::cute_22_recast_reads_u32_storage_as_u16` | a `u32` byte stride |
| CuTe 31 | `kernel_c_recipes_mma.rs::cute_31_gemm_over_the_partitions` | the B partition driven by the wrong thread coordinate |
| CuTe 47 | `kernel_c_recipes_mma.rs::cute_47_identity_tensor_predicate_masks_the_residue` | one column dropped |
| ThunderKittens 1 and 2 | `kernel_c_recipes_tiles.rs::tk_1_2_register_tile_with_a_layout_and_a_swap` | no swap |
| ThunderKittens 3 | `kernel_c_recipes_tiles.rs::tk_3_register_vector_broadcast_down_a_tile` | maxima over the other axis |
| ThunderKittens 38 | `kernel_c_recipes_mma.rs::tk_38_swap_layout_between_two_shared_arrays` | no swap |
| ThunderKittens 39 | `kernel_c_recipes_tiles.rs::tk_39_tile_move_in_the_fragment_layout_stored_transposed` | the second row pair at the wrong offset |

Over the 477 applicable rows these eight move 7 rows from Partial and 1 from No to Yes. ThunderKittens 38 stays declined for an opaque `Tile` allocation, which has no element to index (`declines_an_element_swap_of_an_opaque_tile_by_name`).

## Added after the first list

| Row | Test | Mutants (each asserted to give a different result) |
|---|---|---|
| Triton 18 | `kernel_dot_scaled_recipes.rs::bf16_and_f16_operands_with_group_scales` | every `k` takes the first group's scale |
| Triton 18 | `kernel_dot_scaled_recipes.rs::e2m1_operands_packed_along_the_rows` | read as if packed along `K`; every `k` takes the first group's scale |

The row's open part was the `bf16` and `fp16` operand forms and the unpacked `k_pack`. Both are a scale multiply and an index over elements the IR already loads.

CuTe 40 (`CopyAtom`/`TiledCopy`, `copy`, `copy_if`, `autovec_copy`, `axpby`/`fill`/`clear`), one line per part:

| Part | Test | Mutant (asserted to give a different result) |
|---|---|---|
| copy atom, `copy` | `kernel_c_recipes_copy_atom.rs::a_row_atom_gives_each_thread_a_contiguous_run`, `::a_strided_atom_interleaves_two_threads_over_a_run` | layouts swapped; values step by one |
| `TiledCopy` | `kernel_partition_copy.rs::each_thread_moves_its_partition` | the source's layout on both sides |
| `copy_if` | `kernel_c_recipes_copy_parts.rs::cute_40_copy_if_writes_only_where_the_predicate_holds` | no predicate |
| `autovec_copy` | `kernel_c_recipes_tiled.rs::cute_40_autovec_copy_width_comes_from_the_layouts` | a vector of 16 |
| `fill` | `kernel_c_recipes_tiled.rs::cute_40_clear_fill_axpby` | fill skipped |
| `clear` | `kernel_c_recipes_copy_parts.rs::cute_40_clear_zeroes_a_filled_tensor` | not cleared |
| `axpby` | `kernel_c_recipes_copy_parts.rs::cute_40_axpby_scales_both_operands` | coefficients swapped |

CuTe 17 was left open by these recipes (no recipe gives a tensor value with an owning engine); the tile values below close it.

Mojo 39 (`LayoutTensor` operations: tile, distribute, vectorize, slice, `copy_from`, async copy), one line per part (2026-12-28):

| Part | Test | Mutant (asserted to give a different result) |
|---|---|---|
| tile | `kernel_c_recipes_mojo.rs::mojo_39_tile_at_a_tile_coordinate` | the tile row steps by one element row |
| distribute | `kernel_c_recipes_mojo.rs::mojo_39_distribute_by_a_thread_layout` | contiguous blocks |
| vectorize | `kernel_c_recipes_mojo.rs::mojo_39_vectorize_takes_a_run_of_lanes` | lanes down a column |
| slice | `kernel_c_recipes_mojo.rs::mojo_39_slice_at_a_static_and_a_runtime_coordinate` | the static column dropped |
| `copy_from` | `kernel_c_recipes_mojo.rs::mojo_39_copy_from_converts_between_layouts` | the destination in the source's order |
| async copy | `kernel_c_recipes_mojo.rs::mojo_39_async_copy_stages_a_tile_into_shared_memory` | the source stride |

Mojo 44 (`float8_e3m4` compute), one line per part (2026-12-28). `F8E3M4` is the IEEE reading KISS ratified; Mojo's docstring reads the type finite-only, so both readings have a recipe:

| Part | Test | Mutant (asserted to give a different result) |
|---|---|---|
| IEEE arithmetic | `kernel_e3m4_recipes.rs::mojo_44_arithmetic_on_the_ieee_element_through_casts` | `x * x + x` |
| finite-only read and write | `kernel_e3m4_recipes.rs::mojo_44_every_finite_only_code_reads_as_its_value_and_writes_back` | the exponent bias |
| finite-only arithmetic | `kernel_e3m4_recipes.rs::mojo_44_finite_only_arithmetic_rounds_ties_to_even_and_saturates` | `x * x + x` |

ThunderKittens 20 (complex MMA), 2026-12-28:

| Part | Test | Mutant (asserted to give a different result) |
|---|---|---|
| complex multiply over two real tiles | `kernel_tile_complex_mma.rs::four_real_mmas_give_the_complex_product` | `A`'s imaginary tile not negated |

Pointing the test's main assertion at the mutant makes it fail. The warpgroup complex forms are the same four chains over
`Stmt::Wgmma` (`docs/design-complex-mma.md`) and have no test.

Triton 35 (`float8e4b15` storage, cast and compute), one line per part (2026-12-28). `F8E4M3B15` is reserved, so the bytes
are a `u8` buffer:

| Part | Test | Mutant (asserted to give a different result) |
|---|---|---|
| storage and read | `kernel_e4m3b15_recipes.rs::triton_35_every_byte_reads_as_its_value_and_writes_back` | the exponent bias of the other E4M3 |
| compute | `kernel_e4m3b15_recipes.rs::triton_35_arithmetic_rounds_ties_to_even_and_saturates` | `x * x + x` |
| cast from `f32` | `kernel_e4m3b15_recipes.rs::triton_35_a_cast_from_f32_reaches_ties_and_subnormals` | truncation below `2^-14` |

## Closed by tile values (2026-12-28)

`TileDecl` / `Stmt::TileBind` / `Stmt::TileMap` (`docs/design-tile-values.md`). Each mutant is asserted to give a different result.

| Row | Open part | Test | Mutant |
|---|---|---|---|
| CuTe 17 | a tensor value with an owning engine | `kernel_tile_value.rs::a_tile_nothing_binds_owns_private_storage` | the step between elements |
| CuTe 20 | a vector value over a layout | `kernel_tile_map.rs::a_fragment_is_computed_elementwise_and_written_back` | the scale |
| Mojo 38 | an owning tensor value | `kernel_tile_value.rs::a_tile_nothing_binds_owns_private_storage` | the step between elements |
| Mojo 38 | stage iterator (a loop that slices the stage axis) | `kernel_tile_value.rs::a_loop_cuts_each_pipeline_stage_in_turn` | every step reads stage 0 |

CuTe 17's value is bind-once: a tile is bound once and names one engine and layout; its elements can be stored again.

## Tried and left open

CuTe 18 (address-space pointers), 2026-12-28. The open part is the tensor-memory pointer. A recipe covers a column address
computed and chosen at run time (`kernel_tmem_offset_recipes.rs::cute_18_an_offset_chosen_at_run_time_addresses_tensor_memory`,
with a mutant). The row stays Partial: a tensor-memory address cannot be passed to a function
(`kernel_tmem_offset_recipes.rs::cute_18_tensor_memory_is_refused_as_a_call_argument`).
