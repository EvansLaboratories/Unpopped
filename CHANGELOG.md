# Changelog

**Why this file exists, and it is not bookkeeping.**

Measured 2026-09-06 by diffing each published `.crate` tarball against the tree —
a practice relayed by baracuda as *"keep the last release's consumer code and run
it against the new artifact; it answers what did this fix break, which no gate
written for the fix can ask."*

⚠️ **A public-API diff of `unpopped` 0.9.0 vs the tree reported PURELY ADDITIVE:
292 items → 293, nothing removed. Underneath were TWO behaviour changes in
`unpopped-vocab`, one of them NUMERIC — and both sat at a version number
IDENTICAL to the published one.** A signature diff cannot see a same-signature
behaviour change, and a version check cannot see a tree that never bumped.

---

## `0.176.6` — array sizes from `constexpr` calls (U19)

`unpopped-convert`: an array size, or a `const`/`constexpr` integer local, that comes from a `constexpr` function call (`float s[ceildiv(n, 4)]`) is now read as that value (U19).

`unpopped-convert`: a value-returning lambda with no trailing return type declined. Its type is now deduced, as an `auto`
function's is, when every `return` is certain: literals, parameters, captured scalars and declared locals, with `+ - * / %`,
`& | ^` and shifts; anything else still declines. `auto` functions gain the declared locals too, scoped by block. Oracle
tests in `tests/kernel_body_auto_return.rs`.

`unpopped-convert`: `A += n`, `A -= n` or `A++` on a buffer or vector pointer parameter declined as an assignment to something
that is not a scalar local. A pointer parameter the body moves now has an offset local starting at 0, as a moved pointer local
does; an unmoved parameter lifts as before. Two oracle tests in `tests/kernel_body_param_assign.rs`, scalar and vector pointer
(each failed before the change).

---

## `0.176.5` — the reference interpreter accumulates chained `wgmma` products

Several `Stmt::Wgmma` with `scale_d` into one `d` before the `WgmmaWait` accumulate in the reference interpreter, as PTX ISA 9.5 9.7.17.7.1 describes: such products need no fence between them.

A test of the complex warpgroup MMA as a recipe over real and imaginary tiles (`tests/kernel_wgmma_complex.rs`, ROADMAP U123).

---

## `0.176.4` — fix

A call with written template arguments to an overloaded function template runs the definition its arguments pick (U19). New `kernel_body_deduce_edges.rs` covers this and what a call without `<...>` deduces.

---

## `0.176.3` — test: a tensor-memory column address chosen at run time, as a recipe (union row CuTe 18, stays open)

`tests/kernel_tmem_offset_recipes.rs`: `Stmt::Tcgen05St` and `Stmt::Tcgen05Ld` at a column computed and chosen while the
kernel runs, with a mutant, and the refusal of a tensor allocation passed to a function, which is what keeps the row open.
No IR change.

---

## `0.176.2` — test: `float8e4b15` storage, cast and compute as recipes (union row Triton 35)

`tests/kernel_e4m3b15_recipes.rs`: the bytes of the reserved `f8e4m3b15` element (KISS-CLASSIFY-6.1-0021) in a `u8` buffer,
read into `f32`, computed on and written back with ties to even and saturation at 1.875, against a reference written in the
test, with a mutant for each. The element stays reserved: no IR, vocabulary or emitter change.

---

## `0.176.1` — feat

The CUDA kernel-body lift deduces template parameters through a class-template parameter: a `vec_t<T, n>&` parameter taking a
`vec_t<float, 128>` deduces `T` and `n`, and the parameter binds to the argument's instance struct.

The CUDA kernel-body lift declines an index through an `operator[]` whose return type is not the element's (it would
convert the value), and names the operator when its single return is not an element.

---

## `0.176.0` — **BREAKING**: `Stmt::Tcgen05MmaPair` takes a `disable_output_lane` vector

`Stmt::Tcgen05MmaPair` has a new field, `disable_output_lane: [u32; 8]`, the `disable-output-lane` vector of `.cta_group::2` (PTX ISA 9.5 9.7.18.10). All zero is the default and writes every lane; serialized kernels without the field still read. Code that builds the variant must name it. As the statement itself, it is checked and never interpreted: only an NVIDIA emitter lowers it. A mask that is not all zero is refused with `block_scale` and in a kernel that holds a `tcgen05.shift`.

**Breaking:** the checker refuses a `disable_output_lane` mask that is not all zero on a block-scaled `Stmt::Tcgen05Mma`: the block-scaled syntax of `tcgen05.mma` has no such operand.

---

## `0.175.10` — test

Conformance round 80: a mutation pass over expressions in `expressions.rs` (U19). New `kernel_body_expressions_edges.rs` pins null checks, decided `&&` and `||`, remainders, narrow and wide promotions, arms that read memory and braced scalars.

---

## `0.175.9` — member function templates in the converter

`unpopped-convert` inlines member function templates (`v.cast_load<float>(p)`, `v.template f<3>(x)`, `v.f<3>(x)`, and deduced
`v.f(p)`), with every template parameter bound for the call. A call that does not bind them all, and a member with an explicit
specialisation, decline. Member and operator lookup follows C++ more closely, and declines by name where it cannot choose.
Verified by `tests/kernel_body_member_templates.rs`.

---

## `0.175.8` — test

Conformance round 79: a mutation pass over statements in `statements.rs` (U19). New `kernel_body_statements_edges.rs` pins declined returns and vector stores, chained assignment, pointer and narrow increments, and which `if constexpr` arms are decided at lift.

---

## `0.175.7` — a kernel may assign its by-value scalar parameters (U19)

`unpopped-convert`: `n = 4`, `n += 2` or `n++` on a by-value scalar parameter of the kernel declined as "an assignment to the
parameter". The body now reads and writes a local that starts as the argument, as C++ does; the parameter keeps its position,
and a value the caller bound with `with_param_value` can be assigned the same way. A `bool` parameter stays a `bool`. Oracle
tests in `tests/kernel_body_param_assign.rs` (each failed before the change).

---

## `0.175.6` — union table recounted; complex-MMA row closed by its recipe

The seven-survey union table is re-measured (`docs/ir-union-rescore.md`, seventh measurement): 445 Yes, 30 Partial and 2 No
over 477 applicable rows, with each row that moved since the sixth measurement named. ThunderKittens 20 (complex MMA)
closes on the recipe in `tests/kernel_tile_complex_mma.rs`. Documentation only.

---

## `0.175.5` — `unpopped-convert` lifts `v[i]` through a struct's `operator[]`

A method of one `return <element>;` names the element, for a read, a write and a compound assignment (`kernel_body_subscript_operator.rs`); any other body declines by name. ROADMAP rows U9 (kernel-layer scope complete), U38b and U48 (built) say what is on `main`.

---

## `0.175.4` — test

Conformance round 78: a mutation pass over local declarations in `declarations.rs` (U19). New `kernel_body_declarations_edges.rs` pins declined storage classes, a `__shared__ bool`, a word address in a signed variable and brace lists with comments or nothing in them.

---

## `0.175.3` — docs: recipe-closure scoring note on the 2026-12-13 re-score

`docs/ir-union-evidence/rescore-2026-12-13.md` now points at `recipe-closures-2026-12-27.md` for the rows that list closes. Documentation only.

---

## `0.175.2` — AMD matrix atoms (`mfma`, `wmma`) as `MmaAtom` data

`MmaAtom::amd` and `MmaAtom::amd_int` (module `mma_amd`) build the dense `v_mfma_*` (CDNA 1-3) and `v_wmma_*`
(RDNA 3/4, wave 32 and 64) instructions: 102 atoms, their fragment layouts generated by
`tools/gen_amd_mma_tables.py` from AMD's matrix instruction calculator (MIT, the notice is kept in the generated
files). The interpreter and `unpopped-cpu-c` run them.

New on `MmaAtom`: `blocks()` (independent multiplies over the same lanes: `A` is `M x K*blocks`, `B` is
`K x N*blocks`, `C`/`D` is `M x N*blocks`) and `input_copies(which)` (lanes that hold one `A`/`B` element); `dims` and
`values` account for both. `MmaAtomError` gains `NoAtom` and `Signedness`. `unpopped-cpu-c` now spells an `F16` or
`Bf16` accumulator, rounded once from the `double` sum.

**Emitters:** none here prints an AMD instruction. An emitter that does not print an AMD atom (its name starts with
`amd.`) must refuse it by name; one that assumes `dims` is `M x K` must check `blocks() == 1`.

Not built, refused by name: the sparse instructions, the `xf32` and CDNA 3 `fp8`/`bf8` ones, and
`v_wmma_i32_16x16x16_iu4` at wave 64.

Verified: every atom's element table against one hash per atom computed from the calculator's answers
(`amd_mma_atoms.rs`); every atom through the interpreter against a block-by-block loop (`kernel_amd_mma.rs`);
five of them as compiled C against the interpreter (`kernel_mma_emit_agrees.rs`). Two seeded mutants (a table mode,
the C's block offset) were caught.

---

## `0.175.1` — union rows CuTe 17, CuTe 20 and Mojo 38 closed by tests; the NVFP4 GEMM recipe applies a per-tensor scale

Tests and docs only. `kernel_tile_value.rs` gains the pipeline stage loop and a mutant for the owning tile; `kernel_mx_gemm.rs` applies one `F32` scale per tensor under NVFP4, with a mutant that drops it. Each test passes and its mutant gives a different result.

---

## `0.175.0` — **BREAKING**: tiled copy and MMA objects (`KernelFn::tiled_copies`, `KernelFn::tiled_mmas`) and their thread partitions

`TiledCopyDecl` and `TiledMmaDecl` declare which thread holds which values; `TileFrom::CopyPartition` and `TileFrom::MmaPartition` cut one thread's values as a tile. Both are exact-fit. `TileFrom` gains two variants. Lowered by `KernelFn::resolve_aggregates` like every tile value.

---

## `0.174.1` — comments inside `template<...>` lists are read as comments (U19)

`unpopped-convert`: a comment inside a template parameter list or a template argument list is no longer read as a list entry.
A kernel whose `template <...>` had a comment per line declined as `the template parameter form `comment``, and a comment in
the arguments of a helper call, an explicit specialisation or a class template declined the use too. Four oracle tests in
`tests/kernel_body_templates.rs`, one per shape; each failed before the change.

---

## `0.174.0` — **BREAKING**: `Stmt::TileMap`, elementwise register fragment values

`Stmt::TileMap` computes a tile value elementwise from tile values of the same extents (`ScalarExpr::Input(n)` is the element of the `n`th operand), all reads before all writes. `KernelFn::resolve_aggregates` lowers it to scalar loads and stores; `unpopped-cpu-c` refuses the statement by name, and an emitter needs a match arm.

---

## `0.173.2` — fix

Inline-assembly `cp.async` with a predicate, or with a second instruction in the same template, is now declined instead of lifted.

The enumerators of an unnamed `enum { A, B };` at file scope are now read; they were declined as unknown names. An unnamed enum inside a struct is still not read.

Conformance round 77: a mutation pass over aliases, enums, traits and limit constants in `aliases.rs` (U19). New `kernel_body_aliases_edges.rs` pins enumerator operators, explicit specialisations found through aliases and the types of the C limits.

---

## `0.173.1` — the half-precision atomic max, min and multiply helpers take `&p[i]`

A call such as `atomic::max<__half>(&out[1], v)` declined with `an element that is not a buffer's`, because `&out[1]` on a
buffer lifted as an indexed element and the loop needs a byte address. It now asks for the address as a pointer, as `out + 1`
already did (ROADMAP U19; `tests/kernel_body_half_atomic_cas.rs`).

---

## `0.173.0` — **BREAKING**: `Stmt::TileBind` and `Place::Tile`, tile values (bind, slice, `local_tile`, exact-fit partition, recast)

A tile declared in `KernelFn::tiles` is bound once, from an allocation or from another tile, and read and written through `Place::Tile`; a tile nothing binds owns a `Private` array. `KernelFn::resolve_aggregates` lowers both, so the checker, the interpreter and `unpopped-cpu-c` see none; an emitter needs a match arm that declines an unlowered `Stmt::TileBind`. Tilings and partitions are exact-fit only. Design and limits: `docs/design-tile-values.md`.

---

## `0.172.1` — test

Conformance round 76: a mutation pass over inlining in `inline.rs` (U19). New `kernel_body_inline_edges.rs` pins what an inlined call leaves in its caller, unread arguments, trailing return types and lanes a vector does not have.

---

## `0.172.0` — **BREAKING**: `OpDef::out_view`, an output view (`write_slice`) at the plan layer

`OpDef` and `KernelPlan` gain `out_view` (`OpDef::with_output_view`): a `View::Layout` stores iteration coordinate `c` at element `sum_d c[d] * stride[d]` of the output, and the oracle writes through it (`evaluate_onto` keeps the elements outside the slice). v1 admits it on a single-output `Elementwise` op without a scatter, with a layout that writes no element twice. The plan gate refuses it by name unless the caller's backend declares the new `Backend::output_views` (default `false`), so an existing emitter never receives one; `try_build_plan_output_view` is the direct entry. No contract or recipe is offered, the shape rule is `NotDerivable`, and every kernel lift declines it. (ROADMAP U125)

---

## `0.171.0` — **BREAKING**: `Stmt::Tcgen05MmaPair` takes `a_tmem` and `block_scale`

The two-block `tcgen05.mma` gains the two operands `Stmt::Tcgen05Mma` already has: `a_tmem` (each block's rows of `A`
from its tensor memory, at `m = 256` only) and `block_scale` (`.kind::mxf8f6f4` at `K = 32`, the FP4 kinds at `K = 64`,
and 96 or 128 at `m = 256`; PTX ISA 9.5 Table 50). Both default to `None`; a consumer that builds or destructures the
statement needs them. An emitter that matches with `..` must refuse what it does not print.

NVIDIA only, refused by name by the interpreter and `unpopped-cpu-c` as the statement already is. Verified by
`tests/kernel_tcgen05_pair.rs`; there is no result to compare.

---

## `0.170.4` — test

Recipe tests for `float8_e3m4` compute (union row Mojo 44): IEEE arithmetic through casts, and the finite-only reading of Mojo's docstring over a `u8` buffer (read, arithmetic and write, ties to even, saturating).

---

## `0.170.3` — test

Conformance round 75: a mutation pass over vectors in memory in `vecmem.rs` (U19). New `kernel_body_vecmem_edges.rs` pins a read at another vector type and which `&name` text moves a local to memory.

---

## `0.170.2` — refactor: smaller optimizer cost table (U39 slice AY)

The optimizer cost function hands its binary and unary cases to two functions, each an exhaustive match over its op enum. Every cost is unchanged.

---

## `0.170.1` — feat

The plan gate admits a `View::Reshape` that changes rank when its producer is dense (a `Contig` operand with no broadcast and no reversed axis), on `Elementwise` and `Contraction`; `view_to_layout` answers it for dense producer strides. Every other producer is still refused by name. (ROADMAP U124)

---

## `0.170.0` — **BREAKING**: `Stmt::WgmmaSparse`, the sparse warpgroup multiply (IR and checker)

`Stmt::WgmmaSparse { op, meta, sel }` is `wgmma.mma_async.sp` (PTX ISA 9.5 9.7.17.6): the `Wgmma` in `op` with a
structured-sparse `A`. `K` is twice the dense one (so is a `B` row), `A` is stored packed, `meta` is the thread's
`.b32` metadata and `sel` the sparsity selector. `Stmt` is exhaustive, so a consumer's `match` needs a new arm.

NVIDIA only: the interpreter and `unpopped-cpu-c` refuse it by name, and no emitter in this repository prints it.
The fixture table gains `WgmmaSparse`. Verified by `tests/kernel_wgmma_sparse.rs`; there is no result to compare.

---

## `0.169.7` — test

Conformance round 73: a mutation pass over element and address places in `places.rs` (U19). New `kernel_body_places_edges.rs` pins the subscripts and indices a place declines and the place and scope an atomic takes from how its address is written.

Conformance round 74: a mutation pass over struct parameters in `struct_params.rs` (U19). New `kernel_body_struct_params_edges.rs` pins the declined field and subscript shapes, an out-of-range read of a double array field and a compound assignment to a whole struct.

---

## `0.169.6` — a local array of vectors takes an initialiser list

`const __half2 p[3] = {a, b, c};` declined; each element is now read as a vector value and stored lane by lane, and elements past
the list are zero (ROADMAP U19; `tests/kernel_body_vector_arrays.rs`). A list of scalars for a vector array still declines.

---

## `0.169.5` — docs

Union row Mojo 39 (`LayoutTensor` operations) is closed by recipe tests in `kernel_c_recipes_mojo.rs`: tile, distribute, vectorize, slice, `copy_from` and the async copy to shared memory, each with a mutant.

ROADMAP U124 and U125 record what is left of rank-changing `Reshape` and output views at the plan layer.

---

## `0.169.4` — test

Conformance round 71: a mutation pass over the loop analysis in `loops_support.rs` (U19). New `kernel_body_loop_support_edges.rs` pins the routes by which a loop can change its bound, two references to distinct objects and loops counting down.

A constant loop of exactly 64 trips now unrolls; it was declined as being longer than 64.

Conformance round 72: a mutation pass over the constant-loop unroller in `unrolled.rs` (U19). New `kernel_body_unroll_edges.rs` pins the trip limit, decrements, update types, narrow counters and the loops left alone.

---

## `0.169.3` — `memcpy` writes a scalar local whose address is taken, and reads `sizeof x`

A scalar local whose address is taken anywhere in the source is held in memory, and `memcpy(&h, &b, sizeof h)` into one declined
with `not a scalar local`; it now writes it. The size written `sizeof h`, without parentheses, is read (ROADMAP U19;
`tests/kernel_body_memcpy_locals.rs`).

---

## `0.169.2` — test

Conformance round 69: a mutation pass over the surface write lift in `surface.rs` (U19). New `kernel_body_surface_edges.rs` pins the accepted ranks and texel types, parameter and coordinate spellings, value conversion and each named decline.

Conformance round 70: a mutation pass over the texture read lift in `texture.rs` (U19). New `kernel_body_texture_edges.rs` pins the declined descriptions and parameter spellings, argument counts, integer coordinates, a spaced texel argument and narrow texels used in arithmetic.

---

## `0.169.1` — Added

Recipe tests for `copy_if`, `clear`, `axpby` and `TiledCopy`, each with a mutant.

---

## `0.169.0` — **BREAKING**: `Stmt::ActiveMask`, the mask of the active lanes

`Stmt::ActiveMask { result }` declares a `U32` mask of the warp lanes active where it stands (CUDA `__activemask()`). It
is legal under divergent control. Only an NVIDIA emitter lowers it; the reference interpreter and `unpopped-cpu-c` refuse
it by name. A match over `Stmt` needs the new arm.

---

## `0.168.11` — test

Conformance round 66: a mutation pass over the union value read in `union_pun.rs` (U19). New `kernel_body_union_pun_edges.rs` pins a union that is not a template and the choice of union by name.

Conformance round 67: a mutation pass over the scalar, literal and type-name helpers in `scalars.rs` (U19). New `kernel_body_scalars_edges.rs` pins literal typing, float literal precision, unsigned short promotion, global-scope type names and names that are not a type or a lane.

Conformance round 68: a mutation pass over the template expander aliases and instances in `template_alias.rs` (U19). New `kernel_body_template_alias_edges.rs` pins which alias a name takes, member aliases picked by name, a default type after an explicit argument and a deduced type beside other template arguments.

---

## `0.168.10` — Added

Recipe tests for a block-scaled matrix product with `bf16` or `f16` operands, and with `e2m1` operands packed along the rows.

---

## `0.168.9` — a helper overloaded on vector types is picked by the vector argument

The kernel-body walker typed a vector argument (`x[0]` of a `__half2*`, a `float4` local) as nothing, so a helper with overloads
on vector types (`hadd2(__half2, __half2)` beside `hadd2(__nv_bfloat162, __nv_bfloat162)`) declined with `no overload fits the
arguments`. The argument now has its element type and lane count, and only a parameter written with a vector type of that shape
takes it (ROADMAP U19; `tests/kernel_body_vector_overloads.rs`).

---

## `0.168.8` — fix

A bool field of a local array-of-structs element stored from an int now reads back as 1 for any nonzero value.

Conformance round 64: a mutation pass over class template instantiation in `class_templates.rs` (U19). New `kernel_body_class_templates_edges.rs` pins integer type spellings, repeated pattern parameters, specialisation ranking, aliased arguments, redeclaration and out-of-class static members.

Conformance round 65: a mutation pass over the `switch` rewrite in `switch.rs` (U19). New `kernel_body_switch_edges.rs` pins comments around cases, operator labels, nested switches, loop breaks inside a case, braced fall-through and the shapes left alone.

---

## `0.168.7` — docs: union rows closed by a recipe test, row by row

Docs only, added by pm-assist from the PR description. CuTe rows 22, 31 and 47 and ThunderKittens rows 1, 2, 3, 38 and 39 are closed: each has a recipe test that fails on a mutant. The evidence notes and ROADMAP U6 now say so.

---

## `0.168.6` — test

Conformance round 62: a mutation pass over file-scope constants, `sizeof`, constant sizes, null checks and dynamic shared memory in `globals.rs` (U19). New `kernel_body_globals_edges.rs` pins them against C's rules.

Conformance round 63: a mutation pass over the 1-bit `mma.sync.aligned` lift in `asm_mma.rs` (U19). New `kernel_body_asm_mma_edges.rs` pins the register constraints, the operand counts, that `C` comes from its own registers and the `m8n8k128` atom.

---

## `0.168.5` — feat: autodiff through product scans, sorts, user combines, broadcasts and shuffles (U54)

`unpopped_autodiff::forward` differentiates product scans and a `Block` sort, and keeps collectives with an integer
result; `forward_module` differentiates `ReduceWith` and `ScanWith` over a `Block`. `reverse` differentiates a
`Broadcast` and a `Block` `Shuffle` whose lane operand is a `U32` that reads no local.

`unpopped_autodiff::forward` now differentiates a `Prod` reduction and the `Max` and `Min` scans, inclusive and
exclusive, over a `Subgroup` or `Block`. A scan tie keeps the first lane, as the reduction does; a NaN extreme has a zero
tangent. A product takes no division by a zero lane.

---

## `0.168.4` — refactor: smaller lift, checker and dependent-launch functions (U39 slice BK)

Four functions are split into smaller private ones: `lift_elementwise`, the kernel lift's contraction check, the call
argument check and the oracle's dependent launch. No behaviour change.

---

## `0.168.3` — test

Conformance round 60: a mutation pass over the `cp.async` lift in `cpasync.rs` (U19). New `kernel_body_cpasync_edges.rs` pins the spellings of the shared address, the cache hints, the refused sizes, the predicate operand and the wait count.

Conformance round 61: a mutation pass over the laid-out struct lift in `layout_structs.rs` (U19). New `kernel_body_layout_structs_edges.rs` pins that an index with a side effect runs once, that a member store through one declines, and that a scalar member with an array layout is not moved whole.

---

## `0.168.2` — an exact `double` literal lifts in a `float` kernel (ROADMAP U19)

`0.0`, `0.5`, `1.0` and every other value exact as an `f32` lift as that `f32` widened, so `(x + 1.0) - y` stays `double` arithmetic as in C; an inexact one (`0.1`) still declines. Verified on the oracle with per-operation rounding against a `float`-literal control.

---

## `0.168.1` — refactor: smaller oracle, checker, type and schedule functions (U39 slice BJ)

Five functions are split into smaller private ones: the oracle's vector load and `wgmma` hand-over, the packed half of
the operator typing rule, `check_schedule` and the allocation layout check. No behaviour change.

---

## `0.168.0` — **BREAKING**: an L2 cache policy value replaces the bare L2 priority

ROADMAP U123. `tests/kernel_tile_complex_mma.rs`: four `TileMma` over real and imaginary tiles for `F16` and `BF16`, into
`F32` and half accumulators, checked against a hand formula with a mutant, and the sign flip of the imaginary tile checked on
every sign and exponent of each type. No new statement.

ROADMAP U101. `Stmt::CopyTensor`, `CopyTensorMulticast`, `PrefetchTensor` and `CopyTensorStore` take
`l2: Option<L2Policy>` (was `Option<L2Eviction>`); `Stmt::AtomicRmwL2` and `AccessMark::L2` take `L2Hint` (was
`L2Eviction`). `L2Hint` is a priority or a caller-stated fraction (`L2Fraction`, in (0.0, 1.0]) with a chosen secondary
priority; `L2Policy` is a hint or an address range. Migration: `Some(p)` becomes `Some(p.into())`, `l2: p` becomes
`l2: p.into()`. A serialized priority changes shape and an old one does not load. NVIDIA only, as before.

---

## `0.167.13` — test

Conformance round 51: a mutation pass over the named-lambda lift in `lambdas.rs` (U19). New `kernel_body_lambdas_edges.rs` pins capture lists written with spaces, a lambda named like a source function, a lambda declared under one name in two scopes, and a lambda beside another declarator.

Conformance round 52: a mutation pass over the template-argument constant fold in `template_value.rs` (U77). New `kernel_body_template_value_edges.rs` pins `||`, `&&`, `<=` and `>=` as C reads them, `false` as zero, negative octal and hex literals, and a namespaced unsigned parameter read through its cast.

Conformance round 53: a mutation pass over the `bool` bookkeeping in `bools.rs` (U19). New `kernel_body_bools_edges.rs` pins which `auto` initialisers deduce `bool` (parenthesised, comparison, negation and conditional forms), that a mixed conditional keeps its own type, a `bool*` parameter after a comment, and bool conversion from a float.

Conformance round 55: a mutation pass over the walker tree helpers in `tree.rs` (U19). New `kernel_body_tree_edges.rs` pins a `const` and a `constexpr` file-scope constant with a spread-out type, a double-only kernel computing in double, and the named kernel picked when other functions follow it.

Conformance round 56: a mutation pass over struct values through calls and operators in `struct_ops.rs` (U19). New `kernel_body_struct_ops_edges.rs` pins `auto` and `const auto` taking a struct from a call (through an alias or a template), an operator with a comment before its parameter, and an operator whose parameter is a pointer being refused by name.

Conformance round 57: a mutation pass over the thread-scope `cuda::pipeline` declaration in `cuda_pipeline.rs` (U19). New `kernel_body_cuda_pipeline_edges.rs` pins an initialiser written with spaces, a pipeline pointer declining by name, and a type that only starts with `pipeline` not being taken as one.

Conformance round 58: a mutation pass over vector values built from other vector values in `vector_values.rs` (U19). New `kernel_body_vector_values_edges.rs` pins a parenthesised vector, a helper that calls itself declining by name, a helper chain deeper than the inline limit declining, and a helper with a `volatile` parameter declining.

Conformance round 59: a mutation pass over the half-precision atomic max, min and multiply call in `half_atomic_cas.rs` (U19). New `kernel_body_half_atomic_cas_edges.rs` pins a wrong argument count and a call on an element that is not a buffer's, each declining by name beside a control that lifts.

---

## `0.167.12` — refactor: smaller checker, optimizer, oracle and layout functions (U39 slice BI)

Six functions are split into smaller private ones: the cluster store check, the integer operator gate, the k-best
table, the local definition count, the oracle's mbarrier statement and `view_to_layout`. No behaviour change.

---

## `0.167.11` — test

Conformance round 50: a mutation pass over the buffer-role scan in `roles.rs` (U19). New `kernel_body_roles_edges.rs` pins that a write inside an if arm, an else arm, a counted loop or a while loop keeps a buffer ReadWrite, and that a layout-read buffer written by another route inside a while loop is refused.

---

## `0.167.10` — test

Conformance round 49: a mutation pass over the `__shared__` struct lift in `shared_structs.rs` (U19). New `kernel_body_shared_structs_edges.rs` pins the declines for scalar, pointer, struct and vector array fields, non-name declarators, a launchless lift and oversize arrays, plus bool normalisation and per-block storage.

---

## `0.167.9` — test

Conformance round 48: a mutation pass over `auto` return deduction in `kernel_body/auto_return.rs` (U77). 22 mutants; the existing suite killed 11, and the new `kernel_body_auto_return_edges.rs` (6 tests: every integer width the deduction names; mixed operands take the arithmetic type; a nameless parameter is skipped without hiding the next one; a comment where the value should be counts as no value; a lambda inside keeps its own return type; a bare `return;` among valued ones declines) kills 7 more (18/22). The 4 survivors are judged equivalent or unreachable, not proven: the `f64` spelling (no double lifts under an F32 compute type), the empty-values guard (a `return;` already fails the walk first), the void-return arm for the same reason, and the pointer-declarator filter on a parameter (its name would carry the star and never match an identifier).

---

## `0.167.8` — test

Conformance round 47: a mutation pass over the half-precision atomic helper recogniser in `kernel_body/half_atomic.rs` (U19). 15 mutants; the existing suites killed 10, and the new `kernel_body_half_atomic_edges.rs` (4 tests: comments of every awkward shape and white space written into either helper still lift as the one atomic add; a comment before the parameters or after the last brace is dropped; near misses of either helper, and a changed constant hidden behind a comment, are not recognised) kills 4 more (14/15). The one survivor is judged equivalent, not proven: replacing the guarded `let ... else` on the callee's parameters and body with unwraps cannot change a call that reaches here, because the caller only passes a function definition.

---

## `0.167.7` — test

Conformance round 46: a mutation pass over assignment through a call that returns a reference in `kernel_body/ref_call.rs` (U19). 16 mutants (one, moving a declaration, is a no-op); the existing suites killed 7, and the new `kernel_body_ref_call_edges.rs` (4 tests: a functor call stores to the returned element, with `=`, `+=`, `-=`, `*=` and `<<=`, two instances and a commented body; the right side runs before the call's arguments; a body that is not one `return` declines by name, including one with dead code after the return and one with no return) kills 3 more (10/16). The 6 survivors are judged equivalent or unreachable, not proven: the recursion guards (the walker's inlining depth stops a recursive body first), the push of the callee name, the identifier check on the callee (a non-identifier fails the symbol lookup), the name used in a message, and the reordered declaration.

---

## `0.167.6` — test

Conformance round 45: a mutation pass over template deduction from a vector argument in `kernel_body/deduce_vector.rs` (U19). 16 mutants (1 does not compile); the existing suites killed none of the 15, and the new `kernel_body_deduce_vector_edges.rs` (3 tests: two arguments of one vector type deduce it, for the float, int, uint and half vectors of 2 and 4 lanes from a local, a vector-pointer element, an array element and a `make_` call; two of different vector types conflict by name; a scalar pointer element is not a vector) kills 7 (7/15). The 8 survivors are judged equivalent or unreachable, not proven: the double and bfloat16 spellings (no vector of them lifts under an F32 compute type), the allocation and element symbol arms and the identifier filter on a subscript base (reached through the same spelling by another route), and the pointer lane and struct guards (a scalar or struct pointer element deduces the same spelling elsewhere).

---

## `0.167.5` — test

Conformance round 44: a mutation pass over local references in `kernel_body/references.rs` (U19). 16 mutants; the existing suites killed 5, and the new `kernel_body_reference_edges.rs` (3 tests: a `const bool&` binds a normalised copy; a `const` reference to a loop counter reads it and a plain one declines; a reference declared with a value declines) kills 3 more (8/16). The 8 survivors are judged equivalent or unreachable, not proven: the declarator-list guards (a declared-together value is refused by the declaration path that runs first), the identifier filter and the `__shared__` refusal (the shared declaration is refused earlier), the fixed-counter guard on a non-const reference (the same refusal comes from the referent lookup), the counter mark on a copy, and the rollback of locals after the type probe.

---

## `0.167.4` — feat: forward mode through the maximum and minimum reductions (U54)

Forward-mode autodiff now differentiates a maximum or minimum reduction. A tie takes the tangent of the first lane holding the extreme, as the oracle does. Other non-linear collectives still refuse by name.

---

## `0.167.3` — feat: reverse mode through the sum reduction and the sum scans (U54)

Reverse-mode autodiff now differentiates a top-level sum reduction and an inclusive or exclusive sum scan: the adjoint of a reduction is the reduction of the adjoints, and of a scan the total minus the shifted prefix. Every other collective, a collective in control flow and a kernel with a float Shared or Global allocation refuse by name.

---

## `0.167.2` — docs: a design note for the L2 cache policy value (ROADMAP U101 residue, proposal)

`docs/design-l2-policy.md` proposes an `L2Policy` value (a priority, a fraction-based policy, a range-based policy) in place of the bare `L2Eviction` on the tensor-map copies, the atomic and the access mark, with the fraction stored as `f32` bits, and lists the questions that need a ruling. Docs only; no code.

---

## `0.167.1` — docs: a design note for the ThunderKittens complex MMA (proposal, no code)

`docs/design-complex-mma.md` records the source (ThunderKittens, commit c581269a, MIT) a complex MMA follows (four real MMAs into two accumulators, one rounding per MMA), a recipe over existing `TileMma` statements that reproduces it (an exact sign flip of the imaginary `A` tile, then four MMAs), and the questions that need a ruling. Docs only.

---

## `0.167.0` — **BREAKING**: `Stmt::Prefetch`, the prefetch of one global element at L1 or L2 (ROADMAP U101)

A new `Stmt` variant: `Prefetch { src, level }` with `PrefetchLevel::{L1, L2, L2EvictLast, L2EvictNormal}` (PTX ISA 9.5 9.7.10.16). A hint: the checker admits a readable global buffer element, the interpreter and cpu-c run it as nothing, and NVIDIA emitters lower it. A downstream `match` over `Stmt` needs an arm. `tests/kernel_prefetch.rs` has each rule beside the form that breaks it; a seeded mutant that drops the readable-buffer check fails it.

---

## `0.166.105` — test

Conformance round 43: a mutation pass over `decltype` declarations in `kernel_body/decltype.rs` (U77). 11 mutants; the existing suites killed 6, and the new `kernel_body_decltype_edges.rs` (3 tests: a spaced `decltype( x )`, a float `decltype(auto)`, a parenthesised value anywhere in a declarator list declines) kills 3 more (9/11). The 2 survivors are judged equivalent, not proven: the `decltype((..))` prefix check (the inner text is not a local's name, so the lookup declines the same way) and the `__shared__` refusal (an earlier declaration check already refuses it).

---

## `0.166.104` — test

Conformance round 42: a mutation pass over `std::is_same` and `std::is_same_v` in `kernel_body/type_traits.rs` (U19). 26 mutants (2 do not compile); the one existing suite that touches it (`kernel_body_shared_tile`) killed 8 of 24, and the new `kernel_body_is_same_edges.rs` (3 tests: every spelling and alias gives the right constant; an unknown type, a pair of spellings of one element type and a template-id decline by name; text that is not an `is_same` is not read as one) kills 9 more (17/24). The 7 survivors are judged equivalent or unreachable, not proven: the nesting depth of `)` and the second `>` (a nested template argument list is balanced either way for the spellings a kernel writes), the outer trim, the last-versus-first `>` search, the whitespace normalisation of the second argument and its alias resolution when the first already agrees.

---

## `0.166.103` — test: a tile converted by a copy pair into a transposing layout and back (ThunderKittens 2 and 38)

A test that converts a 4x4 tile by copying it into a tile with the transposing layout and back: the converted tile reads back as the same logical values, its storage order is transposed, and the way back restores the plain order. No row status changes.

---

## `0.166.102` — feat: the `.v2`, `.v4` and `.b128` forms of `Stmt::StoreAsyncCluster` (ROADMAP U92)

`StoreAsyncCluster` takes a packed value of the destination's element type: two lanes of a 32- or 64-bit element, four of a 32-bit element, or any lanes that make 128 bits (PTX ISA 9.5 9.7.10.12). A combine has no vector form and is refused. Checker only; the interpreter and the other emitters refuse it by name. `tests/kernel_store_async_cluster_vec.rs` has each admitted shape beside the one that breaks the rule; two seeded mutants (a `.v4` of 64-bit lanes, a vector combine) fail it.

---

## `0.166.101` — feat: forward mode through the linear collectives (U54)

Forward-mode autodiff now differentiates a sum scan (inclusive or exclusive), a broadcast and a shuffle as well as the sum reduction: the tangent is the same collective over the tangents. Every other collective still refuses, and the message now names its kind.

---

## `0.166.100` — feat: reverse mode admits an affine owner index across a barrier (U54)

In a launch of one block of one dimension, a store to a float Shared or Global allocation at threadIdx.x times a nonzero constant plus a constant is admitted across barriers, as threadIdx.x alone is. An index two threads share, a zero stride and a non-affine index still refuse by name.

---

## `0.166.99` — test

Conformance round 41: a mutation pass over the file-scope constant arrays in `kernel_body/global_arrays.rs` (U19). 14 mutants (1 does not compile); the existing suites killed 5 of 13, and the new `kernel_body_global_arrays_edges.rs` (2 tests: an array whose initialiser cannot be built leaves the next array intact, with its own element type and without a stale boolean mark) kills 2 more (7/13). The 6 survivors are judged equivalent or unreachable, not proven: the launch requirement (every lift here has one), the allocation and hoisted-statement rollback (a failed build leaves nothing a later read can see), the array-kind and initialiser checks (a scalar or an uninitialised declarator fails the array build anyway) and the flush after a build with nothing pending.

---

## `0.166.98` — test

Conformance round 40: a mutation pass over explicit template calls in `kernel_body/explicit_call.rs` (U19). 15 mutants (2 do not compile); the existing suites killed 1 of 13, and the new `kernel_body_explicit_call_edges.rs` (3 tests: a namespace and spaces in the written name; a struct bound to a type parameter supplies its static members, and a second call does not see the first call's binding; an undefined template declines) kills 4 more (5/13). The 8 survivors are judged equivalent or unreachable, not proven: the struct-member binding survives any change to how its key is matched because a source's statics have unique short names, and the `<` guard, the `template_function` kind check and the argument trim are each repeated by an earlier check or by the parser.

---

## `0.166.97` — test

Conformance round 39: a mutation pass over the word-address rounding in `kernel_body/word_address.rs` (U115). 27 mutants; the existing suite killed 9, and the new `kernel_body_word_address_edges.rs` (3 tests: every accepted spelling of the address conversion, the word mask and the half bit gives the same word; the half bit as a value; a zero alignment claim and `a | mask` decline) kills 10 more (19/27). The 8 survivors are judged equivalent or unreachable, not proven: the call-argument pattern (a one-argument cast is all the grammar allows), the identifier checks (a non-name fails the symbol lookup anyway), a no-op mutant, the commutative `&` operand order, and the mask and half constants and result type, which the oracle's values cannot tell apart at these offsets.

---

## `0.166.96` — feat: the per-field vector popcount, `Popc` of a packed value (ROADMAP U75)

`UnaryOp::Popc` on a packed value counts each lane at the lane's own width and returns a packed value of the same lane type; the oracle runs it (`tests/kernel_popc_lanes.rs`, checked against a per-bit loop at 8 and 16 bits). cpu-c declines it by name. Other forms stay held until reviewed.

---

## `0.166.95` — feat: reverse mode admits an overwrite after a read across a barrier (U54 step 1)

Reverse mode of a launch of one block of one dimension now admits a store to a float Shared or Global allocation after another thread read the same element, when no phase both stores and loads the allocation. The gradient matches finite differences on a double buffer without a tape. A phase that both stores and loads an allocation still refuses by name.

---

## `0.166.94` — docs: U54 option A tape design note, I1 and I5 rows closed

A design note for reverse mode through barriers with overwrites: what a tape would keep, a proposed bound of 256 entries per thread and the refusal past it, and a first step that may need no tape. The ROADMAP closes the I1 and I5 rows.

---

## `0.166.93` — refactor: smaller tcgen05 matrix-multiply oracle (U39 slice BO)

The oracle step for the tcgen05 matrix multiply takes its runnable check, destination columns, operand tiles, block scales, per-cell product and K choice as separate functions, run in the original order. Results and traps are unchanged.

---

## `0.166.92` — test

Conformance round 38: a mutation pass over the counted-loop write check in `kernel_body/loop_writes.rs` (U19). 23 mutants (one a no-op); the existing suites killed 1, and the new `kernel_body_loop_writes_edges.rs` (2 tests: a write to the bound or step hidden in a called function, a lambda or a method is refused, at the top of the body, in a branch, and in a nested loop; a call that writes something else lifts) kills 5 more (6/23). The 17 survivors are judged equivalent or unreachable, not proven: most of them need a write that the earlier source scan or the inliner already refuses by name, so the lowered-body check never decides the outcome.

---

## `0.166.91` — refactor: smaller wgmma kernel check (U39 slice BN)

The warpgroup matrix-multiply check takes its shape rules, transposes, types, A operand and B tile with fragment as separate functions, called in the original order. Every refusal and its text are unchanged.

---

## `0.166.90` — test

Conformance round 37: a mutation pass over assignment-as-value, the comma operator and `may_write` in `kernel_body/effects.rs` (U19). 29 mutants; the existing suites killed 9, and the new `kernel_body_effects_edges.rs` (8 tests: a shift keeps its left value before a right operand that writes, by assignment, `++`, a nested write, a source function or a method; a call run for effect inside a comma; an assignment through an element alias) kills 7 more (16/29). The 13 survivors are judged equivalent or unreachable, not proven: the identifier-kind filter (a non-identifier target declines at the symbol lookup anyway), the bool flags (the target is read back already normalised), the lane-count arm, the named-cast exclusions (a cast's operand is walked either way, so the only difference is one extra hoisted local), the template-call and atomic arms, and the non-source-call default.

---

## `0.166.89` — refactor: smaller tcgen05 matrix check (U39 slice BM)

The tcgen05 matrix-multiply check takes its integer form, its 4-bit layout, its accumulator, its tiles, its geometry and its block-scale part as separate functions, called in the same order. Every refusal and its text are unchanged.

---

## `0.166.88` — refactor: smaller coordinate plan check (U39 slice BL)

The coordinate plan check hands its Coord and CoordInt leaves to named functions. The walk over the expression stays whole, and every refusal and its text is unchanged.

---

## `0.166.87` — refactor: smaller optimizer rewrite rules (U39 slice BK)

The optimizer rewrite pass takes one small function per node kind (add, sub, mul, div, neg, abs and relu). The rewrites and their order are unchanged.

---

## `0.166.86` — refactor: smaller oracle fidelity comparison (U39 slice BJ)

The oracle fidelity comparison takes one small function per comparison kind (bit-exact, integer, complex, float). The match over the fidelity stays whole, and every message and result is unchanged.

---

## `0.166.85` — test

Conformance round 36: a mutation pass over the `++`/`--` lifts on elements, members and lanes (`increments.rs` in `unpopped-convert`). 27 mutants; the existing suites killed 15. The new `kernel_body_increment_edges` test file kills 7 more (22 of 27): a step through a reference alias, a member of a struct held in an array, a vector field of a struct, a `double` element, and the refusals read by the rule's own words (a `half` element is not a number, a `bool` member, a pointer-array element, a vector in memory). Five survivors are judged equivalent or unreachable, not proven: the lane count on a one-element allocation, the identifier and subscript guards on the pointer-array check (the later check refuses the same cases), the fixed-scalar guard on a member, and the narrow-operand size limit (a 2-byte step wraps the same either way).

---

## `0.166.84` — test

Conformance round 35: a mutation pass over the `memcpy(&x, p, n)` scalar lift (`memcpy.rs` in `unpopped-convert`). 32 mutants, one of which did not compile; the existing `memcpy` suites killed 11 of the 31 that ran. The new `kernel_body_memcpy_edges` test file kills 10 more (21 of 31): the `std::memcpy` and `__builtin_memcpy` spellings, a fourth argument, a one-byte copy, a 2-byte `short` (with its own sign) and a 2-byte `half`, a destination that is a parameter, a destination that is not `&x` (`*p`, `&a[0]`, `p`), and a source pointer of another element type read a byte at a time. Ten survivors are judged equivalent or unreachable, not proven: a 16-byte arm (no 16-byte scalar exists), the sizeof-by-name and sizeof-by-operand arms (identical text for `&x`), a first-byte shift of zero, a no-op `.or(None)`, and the flush, width, bool and fixed-local guards whose cases decline at a later check either way.

---

## `0.166.83` — refactor: smaller emitter-reference integer reduction (U39 slice BI)

The emitter reference integer reduction takes its identity and its fold step from two named functions. Every result and panic is unchanged.

---

## `0.166.82` — test

Conformance round 34: a mutation pass over the address-of and pointer-offset lifts (`ptr_address_of`, `offset_by` and `scaled_by` in `kernel_body/pointer_ops.rs`). 24 mutants, one of which did not compile; the existing pointer suites killed 12 of the 23 that ran. The new `kernel_body_pointer_ops_edges` test file kills 6 more: the address of an element of a `float4*` moves whole vectors, a pointer to a scalar local reads and writes it at its own type, a float index in an address declines by name, an address with two subscripts declines by name, and a dereference is not read as an address. Five survivors are judged equivalent or unreachable, not proven: the identifier filter on an address-of argument (no other node kind names a vector allocation), the bool flag on a pointer to a bool local (the store normalises either way), one mutant that is a no-op by construction (`.or(None)`), and the two no-whole-byte-size arms (a sub-byte pointee is refused before an offset is taken).

---

## `0.166.81` — refactor: smaller cast legality check (U39 slice BH)

The cast legality check hands the clamp-finite-only targets and the endpoint-kind saturation rule to named functions. Every refusal and its text are unchanged.

---

## `0.166.80` — test

Conformance round 33: a mutation pass over the idiom recognizers (`read_hints` and the vector-width rule in `unpopped-convert/src/hints.rs`, #965). 24 mutants, one of which did not compile; the inline tests and the two integration files killed 14 of the 23 that ran. The new `hints_edges` test file kills the other 9: the smallest counted unroll (2), a count after another pragma (`#pragma omp 4`) that is not an unroll, a directive line (`#define V float4`) that states no vector width, a word with a leading underscore that is not a vector type, and every base type the vector rule names (`char`, `half`, `long`, `ulong`, `ushort` were each droppable unseen). One mutant, a word loop that never advances past an underscore, hangs the reader; the run counts a hang as a kill.

---

## `0.166.79` — refactor: smaller expression-DAG interning (U39 slice BG)

The expression-DAG interning match builds each node from its interned children in one expression, in the same left-to-right order. The DAGs it produces are unchanged.

---

## `0.166.78` — refactor: smaller collective kernel check (U39 slice BF)

The collective check hands its scope check and its value check to named functions. The result-type match stays whole, and every refusal and its text is unchanged.

---

## `0.166.77` — test

Conformance round 32: a mutation pass over the oracle's integer index evaluation (`eval_int_op`, `int_val` and the `CoordInt` / `ConstInt` leaves in `oracle/expr_eval.rs`, #941). 18 mutants; the existing suites killed 5. The new `integer_index_edges` test file kills 9 more, at 1- and 2-byte widths and I32: `Min` and `Max` and each of the six comparisons are read through a `Select` so a swap changes a stored value, a narrow `CoordInt` is compared before any store can wrap it again (300 is 44 at U8, 200 is -56 at I8), a float `Select` condition is rounded to the compute dtype first, and a wrapped narrow sum compares as its wrapped value. Four survivors are judged equivalent, not proven: the type tag of an in-range `ConstInt` is never read back, a raw integer condition is zero exactly when its bits are, an unmasked `int_val` is masked again where it is read, and the compute-dtype wrap in `arith` is masked again at the store.

---

## `0.166.76` — refactor: smaller block-scale kernel check (U39 slice BE)

The block-scaled matrix check hands its kind-by-kind facts and its scale-ID check to named functions. Every refusal and its text are unchanged.

---

## `0.166.75` — refactor: smaller oracle atomic step (U39 slice BD)

The oracle atomic read-modify-write hands its integer form and its flush-to-zero f32 add to named functions. Every trap and result is unchanged.

---

## `0.166.74` — refactor: smaller oracle pointer-set step (U39 slice BC)

The oracle pointer-set step takes one small method per pointer form that needs more than a line (byte view, entry pointer array, peer, kernel pointer array). Every trap and its text are unchanged.

---

## `0.166.73` — refactor: smaller qualified-admissibility plan check (U39 slice BB)

The qualified-admissibility check hands its form check and its per-node check to named functions. Every refusal and its text are unchanged.

---

## `0.166.72` — test

Conformance round 31: a mutation pass over the struct-pointer local lifts (`struct_pointer_local` and `layout_struct_read` in `layout_structs.rs`, `struct_pointer_declaration` in `layouts.rs`; #961). 19 mutants; the existing suites killed 9. The new `kernel_body_struct_pointer_decl_edges` test file kills 5 more: the offset is fixed where the pointer is declared, a pointer declared in a loop body stays in the loop's scope (and shadows an outer one only inside it), a pointer to a pointer or an array declarator declines by the rule's own words, and a pointer initialised from a non-pointer declines by name. Four survivors are judged equivalent, not proven: the lane count of the declared pointer is never read on the layout route, a flush before the offset is pinned has nothing pending there, a laid-out field of count 0 is refused by the layout check, and an element with a side effect already declines before the read.

---

## `0.166.71` — refactor: smaller typed-admissibility plan check (U39 slice BA)

The typed-admissibility check hands its typed-value scan, its expression list, its form check and its typed-value walk to named functions. Every refusal and its text are unchanged.

---

## `0.166.70` — docs: ROADMAP rows C6 (built, blocker gone), I4, I10, D4 and D5 re-read against baracuda 0.166.9; each names what it waits on

Docs only. C6: `vec_width` is already parameterised by `CellFacts::vec_cap_bytes`, and the "baracuda #252" blocker was never a live one, so the row is closed. I4, I10, D4 and D5 were re-read against baracuda `origin/main` (0.166.9 crates published); each now names its blocker (baracuda-side code or a device run, or the missing `sm61` token), and none leaves work for this repo. Verified by reading the rows against `crates/baracuda-cuda-vocab`, `baracuda-cuda-emit/tests/fuzz.rs` and `structure_key.rs` at those refs.

---

## `0.166.69` — docs: ROADMAP U7/U75 name the review hold on the vector popcount and popc-then-compare lowerings

The U7 and U75 rows said these lowerings were declined by name; they are held until reviewed, as the source guard on `UnaryOp::Clz` and the `mma_b1` module docs say. Docs only; no code change.

---

## `0.166.68` — refactor: smaller multi-output plan check (U39 slice AZ)

The multi-output plan check takes its body walk and its per-output operand check as separate functions. Every refusal and its text are unchanged.

---

## `0.166.67` — refactor: smaller output-dtype plan check (U39 slice AX)

The output-dtype plan check hands its elementwise and reduction cases to small named functions. The match over the access kinds stays whole, and every refusal and its text is unchanged.

---

## `0.166.66` — test

Conformance round 30: a mutation pass over the `tcgen05.mma` A-in-tensor-memory checks (`check_a_tmem` and `check_a_columns` in `kernel_check/tcgen05.rs`, #952). 22 mutants; the existing suites killed 15. The new `kernel_tcgen05_a_tmem_edges` test file kills 5 more: an FP8 input, an `m` or `d_lane` refusal and a block-scaled refusal read by the tensor-memory rule's own message (the general checks after it say something close), a column that is not an integer, and a plain A that is not a shared tile. Two survivors are equivalent (a launch-sized tensor allocation is refused earlier as `AllocExtent`; the layout check on a tensor-memory A passes either way).

---

## `0.166.65` — refactor: smaller atomic statement check (U39 slice AW)

The atomic statement check takes one small function per atomic form (read-modify-write, L2 read-modify-write, weak compare-and-swap). Every refusal and its text are unchanged.

---

## `0.166.64` — refactor: smaller kernel argument binding (U39 slice AV)

The oracle kernel argument binder takes one small function per parameter kind (specialization constant, struct fields, pointer array, scalar). Every refusal and its text are unchanged.

---

## `0.166.63` — refactor: smaller kernel phase runner (U39 slice AU)

The oracle kernel phase runner builds its thread context, loads the thread's saved state and stores the context back in small named functions. Behaviour is unchanged.

---

## `0.166.62` — test

Conformance round 29: a mutation pass over the pipeline lifts, `cuda_pipeline.rs` (the thread-scope `cuda::pipeline` object) and the `__pipeline_*` calls in `cpasync.rs`. 31 mutants; the existing suites killed 13. The new `kernel_body_pipeline_edges` test file kills 13 more, with checks for two pipelines in one declaration, a method or a call with the wrong arguments, qualified names written with spaces, a size that is some other call, a source's own `__pipeline_commit`, negative and non-whole counts, shared-to-shared copies, the element type of the destination (float, double, 2-byte short, byte) and a copy whose operands need a helper.

---

## `0.166.61` — refactor: smaller view and gather plan checks (U39 slice AT)

The view and gather plan checks are split by what they check (one view, a layout view, a nested view, the gather index). Every refusal and its text are unchanged.

---

## `0.166.60` — refactor: smaller output-shape derivation (U39 slice AS)

The output-shape derivation takes one small function per access kind (gather, reduction, contraction, window, im2col). Behaviour is unchanged.

---

## `0.166.59` — refactor: smaller scan and row-reduce plan checks (U39 slice AR)

The scan and row-reduce plan checks are split by what they check (dtype, axis, operand roles, expressions). Every refusal and its text are unchanged.

---

## `0.166.58` — refactor: smaller window and row-sort plan checks (U39 slice AQ)

The window and row-sort plan checks are split by what they check (dtype, geometry, operand roles, expressions). Every refusal and its text are unchanged.

---

## `0.166.57` — refactor: smaller plan builder (U39 slice AP)

The plan builder derives each access kind's schedule in its own small function (reduction, window, row sort, im2col, elementwise) and assembles the plan in one place. Behaviour is unchanged.

---

## `0.166.56` — test

Conformance round 28: a mutation pass over the lift of a source's own operators on CUDA vector types (`vector_operators.rs`). 39 mutants; the existing suites left 30 alive. The new `kernel_body_vector_operators_edges` test file covers which definitions are free operators (member and template ones are not), operators written with a space or a comment in the parameters, a different return vector type, a `const` first parameter and a by-value overload of a compound operator, a vector sum on the right of `+=`, a `volatile` operator, `/` and unary against binary `-`, and how a literal, a lane, a helper call, a scalar product and a negation each pick the overload.

---

## `0.166.55` — refactor: smaller oracle reduction evaluator (U39 slice AO); U112 re-review triggers

The oracle reduction evaluator is split into the axis split, the integer scope check, and a run struct (the per-position fold, the coordinates, the epilogue, the output offset). Behaviour is unchanged. ROADMAP U112 and CLAUDE.md now state the lane counts each permute row needs and three cases that need a fresh review before they are built.

---

## `0.166.54` — refactor: smaller oracle elementwise evaluator (U39 slice AN)

The oracle elementwise evaluator is split into a run struct (the gather coordinates, the output values, the scatter target and the combining store) and a combine function. Behaviour is unchanged.

---

## `0.166.53` — refactor: smaller oracle row-reduce evaluator (U39 slice AM)

The oracle row-reduce evaluator is split into a run struct (the input read, one stage fold, the epilogue) and a per-step fold function. Behaviour is unchanged. ROADMAP U21 and CLAUDE.md now state the standing rule for the tiled surface address: the oracle keeps refusing `Stmt::SurfaceStore`.

---

## `0.166.52` — refactor: smaller oracle contraction evaluator (U39 slice AL)

The oracle contraction evaluator is split into a run struct with one method per step (the K-sum pair, the integer source-C add, the epilogue). Behaviour is unchanged for plans the gate admits.

---

## `0.166.51` — refactor: smaller contract emitter (U39 slice AK)

The contract emitter is split into a shape-honesty check, the advertisement, and one function per contract section. Behaviour is unchanged.

---

## `0.166.50` — refactor: smaller oracle window evaluator (U39 slice AJ)

The oracle window evaluator is split into a schedule reader, a per-window accumulator and per-tap read helpers. Behaviour is unchanged.

---

## `0.166.49` — refactor: smaller oracle scan evaluator (U39 slice AI)

The oracle scan evaluator is split into small named pieces (scan setup, the per-element read and write, and one fold step per operation). Behaviour is unchanged.

---

## `0.166.48` — refactor

Smaller key derivation and token checks (U39 slice AH): `derive_unchecked` hands its operand keys and index width to `derive_operand_keys`; `attribute_bad_contraction` hands its scale and precision coordinates to `take_scale_coordinate` and `check_precision_codes`. No behaviour change.

---

## `0.166.47` — refactor

Smaller scatter validation (U39 slice AG): `assert_valid_scatter` hands its composition and body assertions to `assert_scatter_composition` and `assert_scatter_body`. No behaviour change; the assertion messages are unchanged.

---

## `0.166.46` — refactor

Smaller oracle and lift code (U39 slice AF): the tile product `tile_mma` computes each element through `mma_cell` over an `MmaProduct`, with `mma_mode` reading its mode; the expression `tokenize` hands numbers and punctuation to `number` and `punctuation`. No behaviour change.

---

## `0.166.45` — refactor

Smaller mixed-type evaluation (U39 slice AE): `eval_mixed` hands its packed-lane case, its operand evaluation and its per-operation rounding to `extract_lane`, `eval_scalar_operands` and `round_node`. No behaviour change.

---

## `0.166.44` — refactor

Smaller kernel check and launch (U39 slice AD): `check_kernel_with` hands its parameter scoping to `declare_params`; the launch `advance` hands the yield requeue and the barrier release to `requeue_yielded` and `release_or_deadlock`. No behaviour change.

---

## `0.166.43` — refactor

Smaller kernel checks and launch (U39 slice AC): `check_layout` hands its descriptor-offset and tile-offset checks to `check_descriptor_offsets` and `check_tile_offsets`; the launch `release` hands its group search to `ready_groups`. No behaviour change.

---

## `0.166.42` — refactor

Smaller oracle code (U39 slice AB): `eval_row_sort` hands its output buffers, permutation and per-row write to `sort_outputs`, `sorted_permutation` and `SortSink`; `tcgen05_scales` hands its mask to `scale_used_mask` and builds its word with `ScaleWord::new`. No behaviour change.

---

## `0.166.41` — refactor

Smaller kernel call binding (U39 slice AA): `bind_call` hands the rounding of a float argument and the binding of a group argument to `eval_rounded` and `bind_group`. No behaviour change.

---

## `0.166.40` — refactor

Smaller window plan code (U39 slice Z): the `Im2Col` oracle reads its geometry from an `Im2ColDims` value, and `validate_im2col` hands its operand and geometry assertions to `assert_im2col_operands` and `assert_im2col_geometry`. No behaviour change; the assertion messages are unchanged.

---

## `0.166.39` — refactor

Smaller kernel checks (U39 slice Y): `check_async` hands its size, hint and destination checks to `check_async_size` and `check_shared_dst`; `check_matrix` hands its per-lane element count and fragment checks to `elements_per_lane` and `check_fragment`. No behaviour change.

---

## `0.166.38` — refactor

Smaller kernel oracle and checks (U39 slice X): `tcgen05_scales` hands its stride, byte decode and B-duplication check to `scale_stride`, `decode_scale` and `check_b_duplicated`; `check_ld` hands its register, `.red` and `.compress` checks to `check_ld_side`. No behaviour change.

---

## `0.166.37` — refactor

Smaller kernel oracle (U39 slice W): `raw_span` hands its buffer-argument checks to `raw_root`; `tcgen05_ld` takes the statement (it had 9 parameters) and hands the compressed store to `store_compressed`. No behaviour change.

---

## `0.166.36` — refactor

Smaller kernel checks and lifts (U39 slice V): `check_mma_pair` hands its single-block statement to `pair_share` and its alignment rule to `check_pair_n_alignment`; the window lift `taps` hands its loads to `tap_loads`. No behaviour change.

---

## `0.166.35` — refactor

Smaller kernel oracle (U39 slice U): `exec_atomic` hands its read-modify-write and weak compare-and-swap cases to `exec_atomic_rmw`, `exec_cas_weak` and `finish_weak_cas`. No behaviour change.

---

## `0.166.34` — refactor

Smaller oracle functions (U39 slice T): `int_extreme` reads a table of ranges, and the kernel `store` hands its global-buffer case to `global_store`. No behaviour change.

---

## `0.166.33` — refactor

Smaller kernel checks (U39 slice S): `check_tile_mma` hands its accumulator rule to `tile_accumulator_ok`, and `check_copy_bulk` hands its sub-byte alignment checks to `check_bulk_alignment`. No behaviour change.

---

## `0.166.32` — refactor

Smaller C helper-text functions (U39 slice R): the portable-C source of each half, FP8, sub-byte and complex codec helper is a named constant, so `half_helpers`, `fp8_helpers`, `sub_byte_helpers` and `complex_helpers` are a match over constants. The emitted C is byte-identical.

---

## `0.166.31` — refactor

A smaller MMA spelling in `unpopped-cpu-c` (U39 slice O): `mma` hands its refusals to `admit_mma`, its scale lookup to `scale_block` and its block opening to `mma_open`. No behaviour change.

---

## `0.166.30` — refactor

Smaller core functions (U39 slice Q): `cast_bits` hands each of its four cases to a named function, and `packed_node` hands its operation table to `packed_operation`. No behaviour change.

---

## `0.166.29` — refactor

Smaller C cast and integer-operation spellings in `unpopped-cpu-c` (U39 slice P): `cpu_cast`, `cpu_narrow_cast` and `cpu_int_op` hand their arms to named helpers. No behaviour change.

---

## `0.166.28` — refactor

Smaller key-derivation functions in `unpopped-vocab` (U39 slice N): `contraction_from_axes` and `derive_contraction` hand their checks to named helpers (`distinct_role_axes`, `role_extent`, `contracted_extent`, `designated_operands`, `spellable_orders`, `reject_reserved_dtypes`, `weight_block`, `derive_plain_contraction`, `derive_batched_contraction`). No behaviour change; every token is byte-identical.

---

## `0.166.27` — refactor

Smaller C emitter functions (U39 slices L and M): `function_text`, `collective`, `admit` and `launched_body` each hand a block to a named helper (`kernel_binary`, `local_spelling`, `collective_spec`, `admit_types`, `declare_thread_state`). No behaviour change.

---

## `0.166.26` — docs

U11: the link-time constant row is recorded as built (a specialization constant, `KernelFn::spec_consts`); what remains is the emitter that spells `Asm`.

---

## `0.166.25` — refactor

Smaller C-family walker functions (U39 slice K): `counted_for` hands its bound checks to `counted_limit`, and `constant_trips` hands its refusal to `endless_loop`. No behaviour change.

---

## `0.166.24` — feat

A block-scaled weight accumulation policy for contractions (I5): an F32 activation times an I8 or U8 weight with a shared F32 scale per block of K, in the oracle and the plan gate. The kernel lift still declines it by name. Additive.

---

## `0.166.23` — docs

A design note for float activations times packed weights (I5): the oracle meaning, the read-through View, and the first test and mutant.

---

## `0.166.22` — Added

`Frontend::with_hint_target(target)` makes every lift of that frontend report the tuning its source states (`#pragma unroll N`, a vector width) in `Lifted::hints`, each tagged as observed for the target. The default is no target, so every existing lift is unchanged; hints are advisory and the op is identical with and without one. ROADMAP I1 is marked built.

---

## `0.166.21` — Changed

Smaller C-family walker functions (U39 slice J): `collect_groups` reads each case through `case_statements`; `vector_value` hands its derived and composed forms to `vector_value_derived` and `vector_value_composed`; the preprocessor `operand` reads `defined` through `defined`. A pure move; the lifted IR is unchanged.

---

## `0.166.20` — Added

`docs/return-before-barrier.md` states per target what a `Return` before a `Block` barrier means (the checker admits it, the oracle traps `BarrierMismatch`, the serial C declines by name, and the CUDA and SPIR-V/GLSL choices belong to their emitter lanes). One new test runs a single divergent-`Return` kernel through the checker, the oracle and the serial C. No checker change.

---

## `0.166.19` — Added

A row reduction with a per-column weight (RMS norm's gamma, `input(1)` broadcast over rows) is pinned: the op oracle and the lifted kernel agree within the documented tolerance, and reading every input from the first buffer turns the test red. ROADMAP I5 now names the three gaps still open (block-dequant read-through `View`, mixed-dtype `Contraction`, `Access::Attention`) and no longer says it waits on the groupshared ruling, which X4 recorded as answered; the stale "Groupshared / cooperative scope call" decision row is removed.

---

## `0.166.18` — Changed

Smaller C-family walker functions (U39 slice I): `stmt` hands its loop and `return` arms to `loop_statement` and `return_statement`; `struct_declaration` hands each declarator to `struct_declarator`; `params_of_decl` hands each parameter to `template_param`; `call_edits` reads a call's written arguments through `written_arguments`. A pure move; the lifted IR is unchanged.

---

## `0.166.17` — test: conformance round 27 (mutation pass over the weak compare-exchange and multicast red checks in kernel_check.rs; U12b)

Conformance round 27: `check_atomic_stmt`'s `AtomicCasWeak` arm (the failure-order set, the `stored` flag's declaration, the shared `check_cas`) and `check_multicast_red`, `multicast_red_ok`, `multicast_int_op` and `check_multicast_load_reduce`. 30 mutants. The existing suites (`kernel_atomic_cas_weak*`, `kernel_multicast*`, `kernel_cluster_multicast`, `kernel_tensor_copy_multicast`) kill 27: each of the three admitted failure orders and the release and acquire-release refusals, every scope and order of the red, the old-value refusal, every element and op of both tables, and the load-reduce order, place and read-role checks. The new `kernel_multicast_red_packed.rs` (3 tests) kills the other 3: a packed pair of `F32` lanes admitted as the operand of a red, a packed operand of any lane count other than two, and the read-and-write role test relaxed to read-or-write (a red into a read-only or write-only buffer). 30 of 30 killed in all. Two of the new tests also pin what was untested: a pair of `F16` or `Bf16` lanes is admitted (U12b), and nothing else packed is.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.166.16` — feat: the experimental Tuple (0x0D) and Select (0x0E) shape expressions

`unpopped_vocab::shape_expr_ext` holds `ExtShape` (a core `ShapeExpr`, a `Tuple` of shapes, or a `Select` of two shapes on `value op constant`), its canonical codec (`encode_ext_shape`, `decode_ext_shape`: tag `0x0D` with a `u8` count and `u16`-length-prefixed children, tag `0x0E` with an op byte, a length-prefixed `DimExpr`, an inline `i64` constant and two length-prefixed branches; at most eight `Tuple` and `Select` levels, an op byte outside `0..=5` and any malformed blob a typed `ExtDecline`) and `eval_ext_shape` (only the chosen branch is evaluated; a gap anywhere in a tuple, or in a `Select`'s compared value, is a surfaced gap). The result is a `ShapeValue`, so a tuple cannot be taken for a flat shape. The core `ShapeExpr`, `encode_shape` and `decode_shape` are unchanged and still decline both tags. Additive. KISS-OPS-6.20-0013 and -0014 (KISS#907), registry owner Unpopped.

---

## `0.166.15` — feat: reverse mode through barriers in the barrier-uniform subset (U54)

`unpopped_autodiff::reverse` admits a top-level `Barrier` in a launch of one block of one dimension when each float `Shared` or `Global` allocation is stored at `threadIdx.x` in phases before every phase that loads it. The sweep crosses the same barriers backwards and adds to those adjoints with atomics, so the order of the additions is unspecified. Any other barrier is refused by name with the allocation that breaks the shape. Additive: no public type changes. `tests/reverse_barriers.rs` compares the gradient of a tiled neighbour product and a tiled dot with finite differences on four threads; dropping the reversed barrier or making the adjoint add non-atomic turns both red.

---

## `0.166.14` — refactor: smaller C-family walker functions (U39 slice H)

`unpopped-convert`: `new_field` hands the array-field form to `new_array_field`, `lift_reduce_store` hands the Sum-or-Mean decision to `op_with_divisor`, and `constant_trips` takes one `Trip` value instead of five loose ones. No behaviour change: the `unpopped-convert` tests pass and clippy is clean.

`docs/options-u54-reverse-barriers.md` states why reverse mode refuses barriers (adjoint accumulation, reversed phase order, the forward values a phase needs) and three options, with a recommendation. No code change.

---

## `0.166.13` — test: conformance round 26 (mutation pass over struct copy, clone and brace initialisation in struct_copy.rs; U19)

Conformance round 26: `kernel_body/struct_copy.rs` (`clone_struct`, `clone_array_field`, `copy_struct`, `copy_array`, `struct_value`/`struct_local_value`, `struct_reference`, `struct_declaration`, `init_field`, `init_array_field`). 23 mutants, all of which ran. The existing struct, bool-conversion, array-extent and vector-array suites leave 13 alive, and the new `kernel_body_struct_copy_edges.rs` (12 tests) kills all 13: the bool marking and the dimensions of a copied array field (two mutants), a struct-parameter array field copied into a local, the shape guard on a struct value, the by-kind refusal of a copy between same-named fields, a reference to a member struct, an initialised struct array declining, a pointer field's pointee check and its pinned offset, the length limit of an array brace list and the index each element is stored at, a two-dimensional array brace list declining, and the bool marking of a brace-initialised field and array field. 23 of 23 killed in all.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.166.12` — test: conformance round 25 (mutation pass over the member-call lifts in methods.rs; U19)

Conformance round 25: `kernel_body/methods.rs` (the unqualified call inside a method, the functor call, `method_key`, `static_members`, `object_of`, `collect_methods`). 19 mutants; one did not compile, 18 ran. The existing suites (`kernel_body_methods`, `_functor_calls`, `_member_specialisations`, `_struct_operators`) leave 11 of the 18 alive, and the new `kernel_body_methods_implicit_this.rs` (8 tests) kills 7 of those: the unqualified sibling call at all (three mutants: disabled, no `this` lookup, any name taken for a method), a function of the same name winning over a sibling method, an `operator ()` spelled with a space or returning a reference (two mutants), and a struct inside a namespace. 14 of 18 killed in all. 4 survive: the two `flush` removals in the sibling and functor calls (equivalent, as far as I can tell: the statements they would flush are appended back in the same order by the caller, and two tests with effects in both operands of one expression still pass), `static_members` counting any storage class as `static`, and `collect_methods` keeping non-function members (neither observed by any lift I tried; not shown equivalent).

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.166.11` — refactor: smaller C-family walker functions (U39 slice G)

`unpopped-convert`: `texture_read` (87 code lines) hands its texel-type check, the `tex1Dfetch` load and the sampled read to `check_texel_type`, `fetch_stmt` and `sample_stmt`; `inline_function` hands its callee checks to `check_inlinable`; `function` hands the kernel's assembly to `finish_kernel`; `identifier` hands a name with no symbol to `unbound_name` (the `Sym` match stays exhaustive); `fast_math_value` hands its argument conversion to `f32_arguments`. No behaviour change: the 1003 `unpopped-convert` tests pass and clippy is clean.

---

## `0.166.10` — add `RECOGNIZERS`, the list of idiom rules `read_hints` applies (I4 census)

`unpopped-convert` now exports `RECOGNIZERS` and `Recognizer`: each rule `read_hints` applies (`#pragma unroll N`, vector type width), with a source fixture and the hint kinds it must give. A test reads every fixture twice and requires the same hints and spans, and that the list covers every kind the reader emits. This is a census of what the reader recognizes, not a round trip: no emitter in this tree prints hints. Additive. Verified by the new `hints` tests.

---

## `0.166.9` — Added

`unpopped-convert`: a thread-scope `cuda::pipeline` object (`make_pipeline`, `memcpy_async` of 4, 8 or 16 bytes, `producer_commit`, `consumer_wait`, `pipeline_consumer_wait_prior<N>`) lifts to the `CopyAsync`, `AsyncCommit` and `AsyncWait` statements the `__pipeline_*` calls already give; other scopes, shared state and roles decline by name.

---

## `0.166.8` — refactor: smaller C-family walker functions (U39 slice F)

`unpopped-convert`: `bind_param` becomes one method per parameter shape (buffer, vector buffer, scalar, texture, surface), the match on `PShape` kept exhaustive. `declaration` (71 code lines) hands the struct, `auto` and deduced or plain typed forms to three methods and is 38. `store_pointer` (62) moves its byte-region view into a method (47), `lift_preprocessed` (61) moves the walker's table setup into `seed_walker` (41), and `named_call` (61) moves the functional cast into `functional_cast` (45). `bind_call_params` hands its template constants and instance scope to two methods, `deduce_template` hands the per-parameter binding to `deduce_parameters`, `directive` hands `#pragma once` and function-like `#define` to `pass_through_directive`, and `counted_for` hands the step and direction choice to `counted_step`. No behaviour change: the 990 `unpopped-convert` tests pass and clippy is clean.

---

## `0.166.7` — Added

`unpopped-convert`: `__pipeline_memcpy_async` with a constant fourth (zero-fill) argument lifts to a `CopyAsync` that reads the rest and zero-fills the tail; a count that is not a constant or leaves part of an element declines by name.

---

## `0.166.6` — Changed

`unpopped-convert`: a pointer-to-struct local declared inside a loop body now lifts (it is fixed at its declaration each iteration); one re-pointed after its declaration still declines.

---

## `0.166.5` — test: conformance round 24 (mutation pass over the __hfma and __hfma2 lifts; U19)

Conformance round 24: the `__hfma` and `__hfma2` lifts (`half_fma` in `calls_half.rs`, `vector_fma` in `vecmem.rs`, and the `__hfma2` arm of `packed_elem`). 20 seeded mutants; the existing `kernel_body_half_fma.rs` alone leaves 6 of them alive, and the new `kernel_body_half_fma_edges.rs` (5 tests) kills those 6: a float argument accepted by `__hfma`, the two-different-16-bit-types refusal wherever the odd one sits (three mutants), the argument count of `__hfma2`, and the lane type of an `__hfma2` read straight through `__low2float`/`__high2float`. 17 of 20 killed in all. 2 are equivalent in the oracle: an `a * b + c` in place of the `Fma` (the oracle works at f64 and rounds once per statement, so 11-bit-significand products and their sum are exact there; the fused-versus-unfused difference is the emitter's, and the existing tie cases pin the single rounding at 16 bits), once for the scalar and once for the packed form. 1 is not killed: giving `__hfma` the result type `F16` whatever its arguments are; no consumer I tried (`__bfloat162float`, `__hadd` with a bfloat16 operand) observes the tag.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.166.4` — Added

`unpopped-convert`: compound assignment to a CUDA vector in memory (`out[i] += in[i]`) now lifts through the operator the source defines.

---

## `0.166.3` — Added

`unpopped-convert`: unary `-` and compound assignment on CUDA vector locals now lift through the operators the source defines.

---

## `0.166.2` — tcgen05.mma with A in tensor memory: the checker bounds the column and the place

The checker now refuses a tensor-memory `A` whose constant `col` is negative or leaves fewer than 8 columns inside the allocation, and one whose `a` place is not index 0 of the same allocation; a `col` that is not a constant is the emitter's bound. The interpreter treats `collector_a: Some(Discard)` as `None` (the instruction's default), so spelling the default no longer makes a runnable product NVIDIA-only. The tests now pin the block-scaled, f16-accumulator and `d_lane` refusals. The earlier entry for `a_tmem` and `collector_a` said `unpopped-cpu-c` refuses the statement by naming the new fields; it refuses every `Tcgen05Mma` with its existing tcgen05 message, and no emitter in the tree prints either field yet. The checker applies no shape restriction to `collector_a`. Verified by `cargo test -p unpopped -p unpopped-conformance`, clippy `-D warnings` and rustfmt.

---

## `0.166.1` — test: the multimem forms that refuse are pinned over every ElementKind (U24)

`tests/kernel_multicast_refused_forms.rs` writes out the admitted list of `multimem.ld_reduce` and `multimem.red` (element and op) and compares it with the checker over every `ElementKind` and six ops, so admitting a new element or op, the 8-bit floating-point elements included, fails the test until a person edits the table. A mutation that admits `Fp8E5M2` for `ld_reduce` fails two of its tests. The statements carry no accumulation-precision or vector-width field, and the test destructures both without `..` so adding one fails to compile there. No library code changes.

---

## `0.166.0` — **BREAKING**: `Frontend::new` names no math calls; `unpopped::lift::{unary_fn, binary_fn}` removed; `lift_elementwise` takes the tables (I1)

The three `kiss-*` dev-dependencies (`kiss-ref-core`, `kiss-ops-vocab`, `kiss-classify-vocab`) move from 0.7.1 to 0.10.0 and the lock takes `tree-sitter` 0.27.3 (CireSnave 2026-12-24, "latest always"). Dev-dependencies only: nothing shipped changes. `cargo check --all-targets` on unpopped, unpopped-cpu-c and unpopped-convert compiles; tests are run in the PR.

The core no longer names any language's math spellings. `unpopped::lift::unary_fn` and `binary_fn` (the CUDA tables) are removed. `unpopped::lift::lift_elementwise` gains two parameters, `unary_fn` and `binary_fn`, the caller's call-name tables. `unpopped_convert::Frontend::new` now defaults both tables to naming nothing, so a frontend that lifts math calls supplies them through `Frontend::with_intrinsics`. Migrating: a CUDA frontend passes its own `expf`/`sqrtf`/`fmaxf` tables (the removed bodies are in 0.164.1 `crates/unpopped/src/lift.rs`); a frontend that never lifted a math call is unaffected. Consumers found in local checkouts at origin/main: `baracuda-cuda-parse` (calls the removed functions) and `vulkane-hlsl-parse` (relied on the default). Dev-dependencies `kiss-*` 0.10.0 and `tree-sitter` 0.27.3 ride along (CireSnave 2026-12-24, "latest always").

---

## `0.165.3` — Added

`unpopped-convert`: `a + b` (`-`, `*`, `/`) of CUDA vector types now lifts through the free operator the source defines.

---

## `0.165.2` — **BREAKING**: `Stmt::Tcgen05Mma` gains `a_tmem` and `collector_a`

`Stmt::Tcgen05Mma` has two new fields. `a_tmem: Option<Tcgen05ATmem>` reads `A` from a `U32` tensor-memory allocation (`[a-tmem]`): the dense one-block `.kind::f16` form with `F16` or `Bf16` operands and an `F32` accumulator at `m` 128. `collector_a: Option<Tcgen05CollectorOp>` is the `.collector::a` usage (`Fill`, `Use`, `LastUse`, `Discard`). The checker admits both and refuses the other shapes by name; the interpreter and `unpopped-cpu-c` refuse a statement that sets either by name, so only an NVIDIA emitter prints them. The `.ws` forms are still not built. Every literal of `Stmt::Tcgen05Mma` needs the two fields (`a_tmem: None, collector_a: None`).

---

## `0.165.1` — Added

`unpopped-convert` lifts `__hfma` and `__hfma2` on half and bfloat16 values as a fused multiply-add rounded once to nearest even
at the 16-bit type (`Fma` on the 16-bit values).

---

## `0.164.2` — cpu-c prints directed-rounding conversions

`Backend::lower_kernel` of `unpopped-cpu-c` now prints a `Cast` with `TowardZero`, `TowardNegInf` or `TowardPosInf` instead of declining it, for `f32` or `f64` to `f16`, `bf16` or `f32`, for `i32`, `u32` or `i64` to `f32`, and for `i32` or `u32` to `f16` or `bf16`. Each is the nearest-even result plus one exact correction step, written with plain C casts, a comparison and `nextafterf`; there is no `fesetround` and no conversion intrinsic. A directed `Cast` from an `i64` or `u64` to `f16`, `bf16` or `f64`, from a `u64`, with `ClampFinite`, or with `NearestAway`, still declines by name. Tests compile the printed C and compare it with the interpreter on and around every rounding boundary at both signs, and a guard fails if the printed C names an intrinsic, assembly or a vendor conversion call.

---

## `0.164.1` — `read_hints`, idiom recognizers for unroll counts and vector widths (I1)

`unpopped_convert::read_hints(src, &target)` reads the tuning a kernel states, `#pragma unroll N` (N above 1) and C-family vector types (`float4`, `int2`, `uchar3`), and returns each as a `Hint` (`HintKind::Unroll`, `HintKind::VecWidth`) with its byte span. Additive: no existing item changes. Four unit tests, including lookalike names (`float5`, `myfloat4`) that must give nothing.

---

## `0.164.0` — **BREAKING**

non-decimal template arguments are now read in their own base

---

## `0.163.0` — **BREAKING**: `approx` at f64 is admitted on `Div`, `Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2`

A `Qualified` node with `approx` over f64 operands now passes `check_kernel` and the plan gate (ROADMAP U43b) on `Div`, `Sqrt`,
`Rsqrt`, `Recip`, `Exp2` and `Log2`, round to nearest, with no `ftz` and no spelling hint. The oracle computes the exact function
and `numerics_f64::approx_within_f64` checks a device result (4 ulp; `Log2` also has a `2^-49` floor). An emitter's `qualified`
seam can now receive such a node at f64: spell a form inside the bound (the exact function is) or decline.

`unpopped-cpu-c` declines, by name, a kernel that applies a narrowing `float` math function to a `double` value when the kernel's
compute dtype is not F64.
Earlier versions printed the single-precision function (`sqrtf`, `fmaf`) for a double value in a non-F64 kernel.

`numerics_f64::eval_qualified_f64` now accepts `approx` on those operations instead of panicking.

---

## `0.162.6` — Added

`unpopped-convert` lifts `__pipeline_memcpy_async(dst, src, 4|8|16)`, `__pipeline_commit()` and `__pipeline_wait_prior(N)` to
`CopyAsync`, `AsyncCommit` and `AsyncWait`; the zero-fill fourth argument declines by name.

---

## `0.162.5` — Fixed: the cpu-c exactness probe harness no longer fails with "Text file busy"

The test helper `compiler_version` compiled and ran the same `version.exe` from two parallel tests, which raced into ETXTBSY on Linux (seen on the msrv job of #946). It now runs once per process behind a `OnceLock`. Test-only change; no library behaviour moves.

---

## `0.162.4` — `BitcastPacked` to `F32Strict` lanes

`types::bitcast_lane` spells a `BitcastPacked` into `F32Strict` lanes, as it does into `F32` lanes, so `unpopped-cpu-c` and the
other lowerings that use it no longer decline that lane type (ROADMAP U15). Verified by the packed differential test against the
interpreter.

---

## `0.162.3` — a narrow `CoordInt` wraps at its type's width, now stated and tested

`CoordInt(axis, T)` at `I8`, `I16`, `U8` or `U16` (0.162.0) is the coordinate while it fits `T` and wraps at `T`'s width past it, the oracle's rule for
every integer value (coordinate 200 at `I8` is -56; 300 at `U8` is 44). The leaf table and the `Lowering::coord_int` seam doc say so: an emitter spells
the wrapped value or declines. `unpopped-cpu-c` spells the narrow `ConstInt` and the integer arithmetic; it has no `coord_int` seam, so any `CoordInt`, narrow or
wide, is declined there by name. Tests: coordinate 100, 200 and 255 at `I8` and `U8`, 300 at `U8`, and the wrap of `I16` addition, `I8` multiplication and
narrow subtraction. Comments that listed the old four leaf types now say a narrow leaf exists and the cast route in the converter is kept.

---

## `0.162.2` — `CpuC::lower_kernel_with` and `StructAbi`: a struct parameter as a C struct, by value or by address

`unpopped-cpu-c` can now pass a struct-typed parameter (ROADMAP U23) as one C `struct` argument instead of one argument per field:
`CpuC::lower_kernel_with(kernel, StructAbi::ByValue)`, or `ByAddress` for a `const` pointer to it (a `__grid_constant__` parameter).
`StructAbi::Flattened`, and `lower_kernel`, keep the old signature. The kernel body is the same function, now `static`, which an exported
entry point forwards to field by field; the interface carries the `ParamsBlock` of the struct parameter when there is exactly one, with
`by_address` set for `ByAddress`. A launch of several devices with a struct parameter declines by name. Compiled with gcc and run for
both forms against `6.25`, with a seeded mutant of the field forwarding showing the check can fail.

---

## `0.162.1` — the C-family walker lifts a surface write with a boundary-mode argument

`surf1Dwrite`, `surf2Dwrite` and `surf3Dwrite` with `cudaBoundaryModeTrap`, `cudaBoundaryModeClamp` or `cudaBoundaryModeZero` lift to
`Stmt::SurfaceStore` (ROADMAP U21). `x` is written as `i * sizeof(T)`. The reference interpreter refuses the statement and only an
NVIDIA emitter lowers it. A write with no mode is unchanged.

---

## `0.162.0` — **BREAKING**: `CoordInt` and `ConstInt` leaves at `I8`, `I16`, `U8` and `U16`

`check_int_leaf` now admits the four narrow integer types as a `CoordInt` or `ConstInt` leaf type (ROADMAP U1, small-int leaves), each with its own
literal range (`ConstInt(128, I8)` and `ConstInt(-1, U8)` stay `IllegalIntLeaf`). Arithmetic over them wraps at the type's width. An emitter's
`const_int` and `coord_int` seams can now receive these types: spell them or decline. `unpopped-cpu-c` spells them, and its compile-and-run
differential (`integer_index_arithmetic_wraps_like_the_oracle_in_a_real_compiler`) now covers `I8`, `U8`, `I16` and `U16` against the oracle.

---

## `0.161.2` — `Backend::strided_scan`, a sliced input of an innermost-axis `Scan`

`Backend::strided_scan` (default `false`) lets a backend say it reads a sliced streamed input of an innermost-axis `Scan` as
`row * ld + j`: a rank-2 view whose last axis has stride 1 and whose row stride is not the row length (ROADMAP E20). The plan gate
admits that layout only for such a backend, and the oracle reads it that way. `IntegerOpsGate` gains `declares_strided_scan`,
also defaulting to `false`. The opt-in is separate from `strided_row_reduce`. No emitter in this repository changes.

---

## `0.161.1` — `Lifted::hints`, `Hint`, `HintKind` and `Origin`

`Lifted` gains `hints: Vec<Hint>`, empty unless a frontend attaches some with `Lifted::with_hints`. A `Hint` is a `HintKind` (`Tile`, `Unroll`, `Block`, `VecWidth`), the `TargetId` the source was tuned for, an `Origin` (`InHouse`, or `ThirdParty` with project, repository, commit, path, licence and notice) and an optional source byte range. Hints are advisory: they do not change `Lifted::op`. The idiom recognizers, the `Frontend` intrinsic and idiom fields, and the move of `unary_fn` and `binary_fn` out of the `unpopped` crate are not built.

---

## `0.161.0` — **BREAKING**: `ElementKind::S1Z4M11` and the `.kind::ti16` form of `Stmt::Tcgen05Mma`

Adds the element kind `ElementKind::S1Z4M11` (token `s1z4m11`, KISS-CLASSIFY-6.1-0024): a 16-bit signed integer with values in `[-2047, 2047]`, defined by its range. `Stmt::Tcgen05Mma` takes it as the input type of the `.kind::ti16` form: `K` is 16, `A` and `B` are alike, the accumulator is `I32` over `I32` tensor memory, `n` steps by 8 at `m` 64 and by 16 at `m` 128; negation and transposed operands are refused. The oracle runs the form; the C emitter declines the element by name. The KISS corpus files are re-vendored at `7ab8247`. Verified by `kernel_tcgen05` (two new run tests against an independent reference over the whole value range, and a checker test) and the vocabulary token tests.

---

## `0.160.2` — Added: the converter lifts the directed `half` and `bfloat16` conversions (`__float2half_rz/_rd/_ru`, `__float2bfloat16_rz/_rd/_ru`)

`unpopped-convert` now reads the six names into a `Cast` with that rounding (`RoundMode::TowardZero`, `TowardNegInf`, `TowardPosInf`); before, only the unnamed and `_rn` forms were read. The interpreter runs them (`tests/kernel_body_half_conversions.rs` pins both signs and overflow). `unpopped-cpu-c` still declines a directed-rounding narrowing by name.

---

## `0.160.1` — Tests: the portable-C refusal of an early `Return` in a kernel with a barrier or collective (U41)

`unpopped-cpu-c` already refused such a kernel by name; `tests/kernel_return_with_barrier_refused.rs` pins it for a block barrier and a subgroup collective, on kernels `check_kernel` admits, with the same kernel without the `Return` as the control. ROADMAP U41 records it as this emitter's decision.

---

## `0.160.0` — **BREAKING**: an elementwise lift of a 2-D or 3-D dispatch requires a linear store index

`unpopped-convert`: in a 2-D or 3-D dispatch `lift_elementwise`, `lift_elementwise_with` and `lift_elementwise_multi` accept the
store index when it is the linear id (`get_linear_id()`, `get_global_linear_id()`), the 2-D row-major form `id0 * extent1 + id1`
with the dispatch range's own second extent, or the whole id (`out[id]`). Every other index declines as `Unrecognized`. An index
bound from a work-group-local id declines also when it reaches the index through other names.
Verified by `tests/elementwise_dispatch_index.rs`.

---

## `0.159.1` — Added: the portable-C harness for the subnormal probes (U59)

`crates/unpopped-cpu-c/tests/exactness_probe_harness.rs` lifts each `subnormal_probes` set (`F32`, `F16`, `Bf16`; `Mul`, `Add`, two-rounding `MulAdd`, `Fma`) to a kernel, runs it in the interpreter, lowers it with `CpuC`, compiles it with the host C compiler and records the verdict with `ExactnessRecord::for_kernel` (sampled, so an `Exact` admits nothing). `UNPOPPED_EXACTNESS_OUT` appends the records as JSONL. On x86_64 a second build sets flush-to-zero and denormals-are-zero: `F32` and `Bf16` are recorded `Flushes`, `F16` stays `Exact` (its subnormals are normal `float` values). `ProbeOp::MulAdd` now says that the product needs its own statement, because the interpreter rounds an `f32` expression left whole only once. Verified under GCC 12.2 on x86_64 Linux.

---

## `0.159.0` — **BREAKING**: `Stmt::CopyTensorMulticast`, the multicast form of the tensor-map copy

A new statement, `Stmt::CopyTensorMulticast`: `Stmt::CopyTensor` with a program-supplied mask over the blocks of a cluster (`cta_mask`, 16-bit or, with `mask32`, 32-bit). The tile lands at the same shared offset in each named block and completes on each receiving block's own barrier at the same offset. The launch must name cluster dimensions. The checker applies the `CopyTensor` rules, a clustered launch and a `U32` mask; the interpreter and `unpopped-cpu-c` refuse it by name, and only an NVIDIA emitter lowers it. Adding a variant to `Stmt` breaks exhaustive matches. Verified by `tests/kernel_tensor_copy_multicast.rs` and `unpopped-cpu-c/tests/kernel_tensor_copy_multicast_declines.rs`; the fixture count is 128.

---

## `0.158.1` — `tex1Dfetch<T>` of an integer texture lifts (U21)

The converter lifts `tex1Dfetch<T>` for `T` of 8, 16 and 32 bits, signed or unsigned, on a texture the caller states holds `T` texels (`with_texture_texels`): an indexed load that returns the texel as it is. A `float` read of an integer texture (a normalised float in the source) and any other integer form decline by name. Verified by `tests/kernel_body_texture_int.rs` (six texel types on the oracle, declines by name).

The converter lifts `surf3Dwrite(v, s, x, y, z)` for a rank-3 surface the caller states with `LiftContext::with_surface`: one plain linear store at `[z, y, x / sizeof(texel)]`, `x` written as `i * sizeof(T)`. A boundary-mode argument and a floating-point coordinate decline by name. Verified by `tests/kernel_body_surface_write.rs` on the oracle.

---

## `0.158.0` — **BREAKING** `Stmt::ReleaseAsyncGlobal`, an asynchronous release store or add to a global buffer element

A new `Stmt` variant `ReleaseAsyncGlobal { kind, place, value, scope }` with `ReleaseAsyncKind::{Store, Add}`: a store of one, two or four values, or an add of one value, to a global buffer element with release ordering at `Device` or `System` scope. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U92 notes the forms that are not modelled.

`tests/kernel_tcgen05_subslice.rs` writes a two-column and a one-column sub-range of a tensor-memory lane through `Stmt::Tcgen05St` at integer column offsets and reads the whole lane back, comparing with a hand-written array; a mutant that moves the offset by one column differs. No new statement.

---

## `0.157.1` — `AccessMark::L2`, an L2 eviction priority on a marked load or store

A new variant of the non-exhaustive `AccessMark`: `L2(L2Eviction)`, a program-supplied L2 eviction priority on a `MarkedLoad` or `MarkedStore` of a buffer element. It is a hint that changes no value; it is carried alone (not with a cache operator or an L1 priority) and a `MarkedMaskedLoad` does not take it. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse the statement by name. ROADMAP U102 notes it.

A new field `numerics: ModuleNumerics` on `Module` (`FpMode` and a `DenormMode` at `f16`, `f32` and `f64`; the default is not serialized). An `f32` operation flushes when its own `ftz` is set, the module's `f32` mode is `Ftz`, or its function is `fast_math`. `check_module` refuses an operation that flushes in a module whose `f32` mode is `Preserve`. `FpMode::Fast` is a licence an emitter may use; the interpreter still computes the strict result. The interpreter flushes `f32` and refuses `Ftz` at `f16` or `f64` by name; `unpopped-cpu-c` ignores the mode and refuses `Ftz` by name.

---

## `0.157.0` — **BREAKING** `Stmt::AtomicRmwL2`, an atomic read-modify-write carrying an L2 eviction priority

A new `Stmt` variant `AtomicRmwL2 { op, place, value, old, order, scope, l2 }`: an `AtomicRmw` of a buffer element with a program-supplied `L2Eviction`, a hint that changes no value. A form with no old value takes `Relaxed` or `Release`; one with an old value takes `Relaxed`, `Acquire`, `Release` or `AcqRel`. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U102 notes it.

A pointer array whose element type is in the `ClusterShared` space checks as a declaration; `tests/kernel_cluster_pointer_array.rs` pins it. No statement is added.

`tests/kernel_c_recipes_copy_atom.rs` writes a copy atom as a pair of layouts the program names (where each thread starts and how its values step) and applies it as index arithmetic; two atoms, each compared with a hand-written formula and each with a value-changing mutant. No new statement.

A new `Stmt` variant `LaneFact { value, group, relation }` with `LaneRelation::{Contiguous, Constant}` (Triton `max_contiguous` / `max_constancy`): within each aligned run of `group` lanes of a subgroup, neighbouring values differ by one or are equal. Every lane of the subgroup reaches it together; the launch oracle checks the runs and traps with `AssumptionViolated` when one does not hold; `unpopped-cpu-c` ignores it. A divergent reach is `BarrierDivergent`. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U50b and `docs/design-lane-facts.md` are updated.

A new `Stmt` variant: `MarkedMaskedLoad { local, place, mask, fill, mark }`, a `MaskedLoad` of a buffer element with a program-supplied `AccessMark::Cache` or `AccessMark::Evict` (a hint, never a meaning). Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. The mark is a field the program supplies; nothing in the crate computes one. ROADMAP U102 notes the form.

The converter lifts `__match_any_sync(0xffffffff, v)` to `Collective { kind: MatchAny, scope: Subgroup }`, the mask of lanes whose value is bit-for-bit equal, under the same full-mask and 32-lane rules as `__ballot_sync`; a partial mask or a wrong argument count declines by name. `__match_all_sync` (it also writes a predicate through a pointer) still declines. Only an NVIDIA emitter lowers the statement. Verified by `crates/unpopped-convert/tests/kernel_body_sync_votes.rs`.

A new `Stmt` variant `SurfaceStore { buffer, coords, layer, value, boundary }` with `SurfaceBoundary::{Trap, Clamp, Zero}`: it writes one, two or four elements of a writable buffer parameter of rank 1 to 3 at integer coordinates (a layer counts as the first dimension). Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U21 notes the statement.

`ExecId::WarpRole { first, warps }` is the predicate of a warp role: an `if` of it with no `else` is a region run by the subgroups `first..first + warps` of one block. The checker (`KernelError::WarpRoleUnsupported`) refuses a range outside the block, an overlap, a nesting, an `else`, a block-wide barrier inside a role, the leaf inside a larger condition, and a launch with no single subgroup size; a named barrier is allowed. The uniformity pass treats the value as the same for every lane of a subgroup. Only an NVIDIA emitter lowers it: the interpreter and `unpopped-cpu-c` refuse it by name. See `docs/design-warp-role.md` and `tests/kernel_warp_role.rs`.

---

## `0.156.1` — test: launch_cases gains six cases over 2-byte floats and 4-bit integers (append-only)

`unpopped::launch_cases::launch_cases()` gains a fourth slice, appended after the params block (no existing case changes, so a pinned consumer's earlier cases are the same bytes): `f16_add`, `bf16_add` (one operation, 0 ULPs), `f16_fma`, `bf16_fma` (`|a|*|b|+|a|`, 3 ULPs like the F32 case) over `[5, 7]` with block 4, grid 2; and `u4_copy`, `i4_copy`, which read seven packed 4-bit values (the last byte half used) and widen each to `I32` with a wrapping cast, one thread per element. A sub-byte buffer is read-only in a kernel, so the 4-bit cases widen into an `I32` output rather than store a 4-bit value.

The oracle runs all six. `unpopped-cpu-c`'s interface test passes on them; its C comparison is skipped on a box with no host C compiler, so CI's gcc is the first run of those. Baracuda's census rerun follows any corpus change. Vulkan and CUDA emitter results on the 4070 and 610M wait on emitters built on this unpopped (the published ones require 0.143.x).

---

## `0.156.0` — **BREAKING**: `Stmt::ImageQuery`, the size or level count of an image

A new statement `Stmt::ImageQuery { local, buffer, query }` with `ImageQueryKind::{Size(axis), Levels}` declares a `U32` local as the texel count of a readable buffer parameter along one dimension, or as its level count (always 1; a mip chain is not modelled). The checker refuses a write-only buffer and an axis at or past the buffer's rank; the interpreter answers from the argument's shape; the uniformity pass treats the value as launch-uniform; `unpopped-cpu-c` refuses it by name. It reads no texel. Every exhaustive match on `Stmt` gains an arm. Verified by `tests/kernel_image_query.rs`.

---

## `0.155.5` — layout conversion between tiles as a recipe over a copy

`docs/design-layout-convert-recipe.md` states that a tile's layout is a property of its type and that converting between layouts is a copy between two tiles (`TileLoad` with `transpose`, or a `Load` and `Store` pair through two allocation layouts), and `tests/kernel_layout_convert_recipe.rs` checks a 4x4 transposing layout against the plain-layout control. The ROADMAP U119 row is recorded as not built (decided 2026-12-21). No statement, field or variant is added.

---

## `0.155.4` — ROADMAP: U121 elect recorded as decided

A new ROADMAP row U121 records elect as not built (decided 2026-12-21), with the fixed lane `invoke_one` form built and any other form only on need. No code changes.

---

## `0.155.3` — ROADMAP: U65 slice 4 recorded as decided

The ROADMAP U65 row records slice 4 as not built (decided 2026-12-21) and the explicit offsets and extents form as built. No code changes.

---

## `0.155.2` — a binary partition of a warp as a recipe over the ballot and the masked collective

`docs/design-cg-partitions.md` states how a tiled, binary or labeled partition of a warp is written with the statements that exist (`Ballot`, `MatchAny`, `MaskedCollective`, `MaskedSync`), and `tests/kernel_partition_recipes.rs` checks the binary form (it passes `check_kernel`; the interpreter refuses the masked reduction by name). No statement, field or variant is added.

---

## `0.155.1` — `try_build_plan_wide_out`, a plan entry for a float contraction with a wider output

`plan::try_build_plan_wide_out` plans a float contraction whose `out_dtype` is `F32` or `F64` (no narrower than its `F16`, `Bf16` or `F32` operands) when the key carries the same output dtype (`CellFacts::accumulator`); the oracle stores the epilogue in that dtype. A cell that does not fit declines by name with `ContractionDecline::WideOutMismatch` (a new variant of a `non_exhaustive` enum). `try_build_plan` is unchanged: it still refuses such an `out_dtype` on a float contraction, so a backend that stores the operand dtype never receives one. A backend calls the new entry only after it stores the output dtype or declines it.

---

## `0.155.0` — `ScheduleSpec::mainloop`, the mainloop kind as schedule data

**BREAKING** `ScheduleSpec` gains `mainloop: Option<MainloopKind>` (`CpAsync`, `Tma`, `TmaPingpong`, `TmaCooperative`), and `ScheduleField::Mainloop` (name "mainloop kind") appears in `set_fields` when it is set. Data only: an emitter honours the kind or declines it by name; nothing lowers it. A stored schedule without the field loads as unset.

---

## `0.154.7` — `try_build_plan_multi_batch`, a plan entry for a contraction with several batch axes

`plan::try_build_plan_multi_batch` plans a contraction with several `Batch` axes (the same count on both operands, outermost in both and in the output). The oracle runs over the product of the batch extents, first axis slowest. `try_build_plan` is unchanged: it still refuses a second `Batch` axis by name, so a backend with a single batch coordinate never sees one. A backend calls the new entry only after it lowers or declines the extra batch axes itself. The role-validation and integer-policy checks of the contraction gate are split into named helpers.

---

## `0.154.6` — `try_build_plan_multi_k`, a plan entry for a contraction with several K axes

`plan::try_build_plan_multi_k` plans a contraction whose contracted extent is declared as several `ContractedK` axes (the same count on both operands, at most one `Batch` axis). The oracle sums over the product of the K extents in ascending order, first axis slowest. `try_build_plan` is unchanged: it still refuses a second `ContractedK` by name, so a backend that indexes K as one axis never sees one. A backend calls the new entry only after it lowers or declines the extra K axes itself.

---

## `0.154.5` — `TileTy` and `TileDecl`, a tile value's type

`KernelFn::tiles` declares tile values: `TileDecl { name, ty: TileTy { elem, space, layout } }`. `check_kernel` refuses an empty or repeated name, a layout that reaches past an `I32` offset, and a space other than `Global`, `Shared`, `Private` or `Constant` (`KernelError::TileDecl`). Declarations only: no statement reads or writes a tile yet, and a kernel without tiles keeps its text and revision hash. Covered by `tests/kernel_tile_ty.rs`.

---

## `0.154.4` — docs: tile value status

`docs/design-tile-values-views.md` and ROADMAP U6 state that views are the sub-tile mechanism and the tile value is built separately, `TileTy` and `TileDecl` first. Docs only.

---

## `0.154.3` — docs: ROADMAP records the 2026-12-20 rulings on lane facts, pointers, warp roles, the barrier completion function and F8E3M4

ROADMAP rows U50b, U104, U106 and U47 record: lane facts use the checked cross-lane fact statement; alias analysis and base-address rewriting are outside the IR; a warp role is assigned within one thread block only; the `cuda::barrier` completion function is a recipe over existing statements; `F8E3M4` is stored-only. Docs only.

---

## `0.154.2` — docs: the sixth union measurement

The sixth IR-union measurement at `origin/main` `96216be1`: 400 of 477 applicable rows Done, coverage index 91.2% (fifth: 84.3%). Docs only; limits are in `docs/ir-union-rescore.md`.

---

## `0.154.1` — the kernel-body frontend lifts `__ballot_sync`, `__any_sync` and `__all_sync`

A full-mask (`0xffffffff`) vote in a 32-lane subgroup lifts to the IR's subgroup `Collective::Vote` (`Ballot`, `Any`, `All`), returning a `U32`. A partial member mask, a wrong argument count and a launch whose subgroup is not 32 decline by name. Covered by `tests/kernel_body_sync_votes.rs`.

---

## `0.154.0` — **BREAKING**: an elementwise lift declines an index bound only from a work-group-local id

`lift_elementwise` and `lift_elementwise_multi` decline by name (`LiftError::Unrecognized`) a kernel whose subscript index is bound, in one declaration, only from an id that is local to a work-group or thread block (`get_local_id`, `threadIdx` without a block id, `SV_GroupThreadID` and the like). An index bound from the global id, or from a block id combined with a thread id, lifts. Covered by `tests/elementwise_index_binding.rs`.

---

## `0.153.0` — **BREAKING**: `LiftContext` gains a public `surfaces` field; the converter lifts linear surface writes

`unpopped-convert` lifts `surf1Dwrite(v, s, x)` and `surf2Dwrite(v, s, x, y)` on a `cudaSurfaceObject_t` parameter the caller states through the new `LiftContext::with_surface` (dimension and texel type) to one plain linear store: `surf1Dwrite` at byte `x` of the buffer, `surf2Dwrite` at `[y, x / sizeof(texel)]` where `x` is written as `i * sizeof(T)` or `i * N`. An index outside the buffer traps like any buffer store. A boundary-mode argument, the other surface forms and every surface read decline by name. `LiftContext` gains a public `surfaces` field, so a struct-literal caller of it must state the field. Verified by `tests/kernel_body_surface_write.rs` against the same store through a pointer.

---

## `0.152.1` — converter lifts three-dimensional texture reads

`unpopped-convert` lifts `tex3D<float>(t, x, y, z)` for a texture the caller states with three dimensions (`LiftContext::with_texture`, rank 3): `Stmt::Sample` over a rank-3 buffer, `x` the last dimension, nearest or linear, clamp only. A layered three-dimensional texture declines by name. Verified by `tests/kernel_body_texture_3d.rs` (reads of a volume whose texel values name their positions).

---

## `0.152.0` — **BREAKING**: `TextureSpec` gains a public `texel` field; the converter reads narrow-float texels

`unpopped-convert` lifts `tex1Dfetch<float>`, `tex1D<float>` and `tex2D<float>` (and the layered forms) over a texture whose texels are `F16`, `Bf16`, `Fp8E4M3FN` or `Fp8E5M2`, stated through the new `LiftContext::with_texture_texels`: each texel widens to `float` exactly. An integer texel type declines by name. `TextureSpec` gains a public `texel` field, so a struct-literal caller of it must state the field. Verified by `tests/kernel_body_texture_texels.rs` (hand-encoded texel bytes against the oracle).

---

## `0.151.0` — **BREAKING**: `check_kernel` refuses a `CopyAsync` or `CopyBulk` of sub-byte elements whose source starts mid-byte

A copy of sub-byte elements must start on a byte boundary at the source as well as at the destination: `check_kernel` refuses a `CopyAsync` or `CopyBulk` whose global-buffer source coordinates are not, by their form, multiples of the elements in a byte (`KernelError::AsyncUnsupported`, naming the copy and "an index that is not a whole byte"). A kernel whose source index is a multiple of the elements in a byte (a constant, a product with such a multiple, a sum of two) is accepted. Covered by `tests/kernel_subbyte_shared_copy.rs`.

---

## `0.150.0` — **BREAKING**: `TextureSpec` gains a public `layered` field; the converter lifts layered texture reads

`unpopped-convert` lifts `tex1DLayered<float>(t, x, layer)` and `tex2DLayered<float>(t, x, y, layer)` onto `Stmt::Sample` with `layer`, for a texture the caller states through the new `LiftContext::with_layered_texture` (the buffer's first dimension is the layer; the layer is clamped and never filtered). A layered form on a texture not stated layered, and a plain form on one that is, decline by name. Verified by `tests/kernel_body_texture_layered.rs` against a reference written without the oracle. `TextureSpec` gains a public `layered` field, so a struct-literal caller of it must state the field.

---

## `0.149.1` — a `T*` view of a byte region stored in a pointer array lifts as `PtrExpr::ByteView`

The C-family lifter turns `T* s[2]; s[0] = (T*)sp;` over a `U8` or `I8` allocation or buffer into `PtrExpr::ByteView` at the byte offset as written, where it declined by name before. Nothing rounds or masks the offset: one that is not a whole `T` traps when the view is set. A base of another element type still declines by name. `tests/kernel_body_pointer_carve.rs` runs the carve-up on the oracle, with a misaligned step and a base that is not bytes beside it.

---

## `0.149.0` — **BREAKING**: `Stmt::Sample` gains `layer`, a layered texture read

`Stmt::Sample` has a new field `layer: Option<ScalarExpr>`. With a layer, the buffer has one more dimension than `coords`, the layer is its first dimension, an integer that is never filtered and is clamped to the buffer, and the coordinates filter the rest (the layered 1D and 2D reads of CUDA). `check_kernel` requires an integer layer and at least one coordinate. The interpreter reads the clamped layer and filters inside it. A constructor of `Stmt::Sample` names `layer: None` for the unlayered read it had. `tests/kernel_sample_layered.rs` covers the 1D and 2D reads, the clamp, and each refusal beside an accepted control.

---

## `0.148.2` — docs

Design note for U90, an IR-level static `if`/`for`: it is needed only for a constant bound after the kernel is built, and waits for a named kernel.

---

## `0.148.1` — docs

ROADMAP row U118 names its blocker.

---

## `0.148.0` — **BREAKING**: `PtrExpr::ByteView`, a typed view of a byte region as a pointer value

`PtrExpr::ByteView { base, byte_offset }` sets a pointer local to the address `byte_offset` bytes into a `U8` or `I8` allocation (`Shared` or `Private`) or buffer, read and written as the local's pointee type. The offset is never rounded or masked: a multiple of the pointee size is a view and anything else traps when the pointer is set; later `Offset`s count pointee elements. `check_kernel` refuses a base that is not a byte element, a constant allocation, a peer pointer and a pointee that is not a whole number of bytes. The interpreter reads and writes through the view as byte-addressed access of the allocation. `PtrExpr` gains a variant, so a matching `match` over it needs an arm; every emitter declines it by name. `tests/kernel_ptr_byte_view.rs` covers reads at a byte offset and scale, a store read back as bytes, the misaligned traps beside an aligned control, the out-of-range trap beside an in-range control, and the checker refusals.

---

## `0.147.4` — `LiftContext::with_param_value`, a lift binds a scalar kernel parameter to a constant

A caller can bind a scalar kernel parameter to an integer or float value for one lift (`LiftContext::with_param_value(name, ParamValue::Int(..) | Float(..))`). The lifted body reads the constant; the parameter stays in the signature, so every other parameter keeps its position. A value that does not fit the parameter exactly, or a name that is no scalar parameter of the kernel, declines by name. `ParamValue` is a new public type; no IR item and no KISS byte changes. `tests/kernel_body_param_value.rs` runs each of integer, float, double and byte parameters bound and unbound with the argument passed in both.

---

## `0.147.3` — `Stmt::Sample` reads FP8 texels

`check_kernel` accepts `Fp8E4M3FN` and `Fp8E5M2` texel buffers for `Stmt::Sample` (each widens to `F32` exactly, so the filter weights act on the texel's own value); the oracle reads them with its ordinary load. `tests/kernel_sample_fp8.rs` checks nearest and linear reads of both formats, and that `I32` texels stay refused.

---

## `0.147.2` — `Stmt::Sample` reads a rank-3 buffer and exactly-widening element types (U21)

`check_kernel` now accepts a `Stmt::Sample` of a `Read` buffer parameter of rank 1 to 3 (it was 1 or 2) whose element is `F32`, `F16`, `Bf16`, `I8`, `U8`, `I16` or `U16` (it was `F32`): each widens to `F32` without rounding, so the filter acts on the texel's own value. A rank-3 linear read weighs eight texels, last dimension first. The oracle already interpolated over any rank and read any element; other emitters keep declining `Sample` by name. `tests/kernel_sample_rank3.rs` checks trilinear and nearest reads against hand-computed values, the integer and half texels, and the refusals (rank 4, `I32`) each beside an accepted control.

---

## `0.147.1` — `cfamily::param_ctype`: a half plan's runtime scalar param is a `float` (D3)

A half (`F16` or `Bf16`) plan's runtime scalar param is declared `float`: the caller passes a float value, the plan computes in `float` and encodes once at the store (the U26 contract). Every other dtype is unchanged. `tests/half_scalar_param.rs` checks every 16-bit input pattern for `F16` and `Bf16` against the oracle through a real C compiler.

---

## `0.147.0` — **BREAKING**: `check_kernel`: a CopyAsync or CopyBulk into a sub-byte Shared array must start on a byte (U9e)

A `CopyAsync` or `CopyBulk` whose destination is a `Shared` allocation of a sub-byte element (`I2`, `U2`, `I4`, `U4`, `F4E2M1`, `B1`) is now refused unless its first destination index is, by its form, a multiple of the elements in a byte: a constant, a product with such a multiple, or a sum of two. Both statements move whole bytes, so a copy that starts mid-byte could share a byte with another copy; the sub-byte `Store` refusal (U9b) already covers the element-wise write. A kernel the checker accepted before (a mid-byte start) is now refused, which is why this is Breaking. An element of 8 bits or more is unchanged. `tests/kernel_subbyte_shared_copy.rs` pairs each refusal with an accepted control.

---

## `0.146.15` — `tile_program`: Dot, a product of two square f32 tiles through Shared (U65 slice 3)

`TileExpr::Dot` now lowers for two `f32` tiles of `n x n` (the tile length is `n * n`; one tile length for every tile means a product fits only where rows, columns and K are one square). Element `[i, j]` is the sum over `k` of `a[i, k] * b[k, j]`, folded left to right from `k = 0`, each product and each running sum rounded on its own (no fused multiply-add), the first product taken as it is. The lowering is two `Shared` arrays written in element order, a `Barrier`, a read loop per result element; no new statement and no emitter change. A tile that is not square is still declined by name (`dot: ...`); a product of a predicate or an index tile is `Malformed`. The array interpreter is the reference and does not model `Shared`; `tests/tile_program_dot.rs` checks the lowered kernel against it bit for bit and against a hand-computed fold, with a control that the data tells the fold order apart from the reverse.

---

## `0.146.14` — added

`tile_program`: `Trans` transposes a rank-2 tile (U65 slice 2): one `Shared` array written in element order, a barrier, a read at the swapped index, a barrier. A tile now has a shape, and tiles of different shapes in one operation are refused by name.

---

## `0.146.13` — a block-level program may use a rank-2 tile with row and column indices and a reduction along one axis (U65 slice 1)

`TileProgram::with_cols`, `TileExpr::Row`/`Col` and `RowReduce`/`ColReduce` (sum, max, min, product): each row is folded left to right, each column top to bottom, through a `Shared` copy and one ordinary barrier. The lowered kernel equals the array interpreter bit for bit (`tests/tile_program_axis.rs`).

---

## `0.146.12` — a block-level program may reduce a whole tile by max, min or product as well as sum (U65 slice 0)

`TileExpr::Max`, `Min` and `Prod` fold a tile through the same stated-order `Shared` tree as `Sum`. `Max` and `Min` follow the IR rule (a NaN wins, the earlier operand is kept on a tie). The lowered kernel equals the array interpreter bit for bit (`tests/tile_program.rs`).

---

## `0.146.11` — oracle runs pin the deduced and computed template forms (deduced auto return, computed and bool arguments); decltype declines by name (U77)

A deduced `auto` return, `f<2 + 1>`, `f<true>` and a deduced `bool` parameter already lifted; they now have oracle runs against C, and the U77 row says so. No walker change.

---

## `0.146.10` — ROADMAP text brought to current state: U9c, the U19 open items each with a blocker, the pointer-to-struct local decline (docs only)

U9c is rewritten as built, with what is declined by name; the U19 row lists its open items with their blockers and records which earlier open items are built since. No code change.

---

## `0.146.9` — a template argument written as a file-scope constant or arithmetic over one binds in a call whose other parameters are deduced (U19)

`put<SCALE * 2>(y, x)` and `tile_load_row_major<THREADS>(tile, src, stride)` (a named `constexpr` as the written argument) now bind the argument as a constant of the body; before, only a literal integer was read. A name that is no integer constant declines by name. Checked on the oracle (`tests/kernel_body_explicit_named_arg.rs`).

---

## `0.146.8` — a struct array field sized by arithmetic over file-scope constants lifts (`float data[ROWS][COLS + 1];`) (U19)

The extent of a struct array field may be integer arithmetic over literals and file-scope `constexpr` names, as a class template with named-constant arguments produces. A name that is not a constant integer declines by name. Checked on the oracle (`tests/kernel_body_array_extent_expr.rs`).

---

## `0.146.7` — a pointer stored in an array whose base has another element type (a byte buffer viewed as `T`) declines by name instead of lifting an invalid pointer (U19)

A pointer into a byte buffer or allocation, viewed as `float*` at a known whole-element offset and stored in an array of pointers, lifted to a pointer the checker rejected as `Invalid`. It now declines by name: an IR pointer is typed by its base. A wrapping integer conversion of an offset also keeps its alignment divisor.

---

## `0.146.6` — the C-family walker lifts a padded shared-memory tile and its helpers: a `__shared__` struct of arrays, assignment through an `operator()` that returns a reference, explicit leading template arguments with the rest deduced, `std::is_same`, and `const S&` views (U19)

A `__shared__` struct whose fields are all arrays becomes one shared allocation per field; a scalar, nested-struct or pointer field declines by name. `tile(r, c) = x` (and compound assignment) stores through an `operator()` or helper whose body is one `return <element>;`. A helper called with its leading template arguments (`load<256>(tile, src, stride)`) binds them and deduces the rest; a non-type argument is a constant of the body, and a parameter bound to a struct reaches that struct's static members. `std::is_same<A, B>::value` and `std::is_same_v` are constants over the aliases and member types in scope. `const S& view = t;` is a second name for the instance. Checked on the oracle (`tests/kernel_body_shared_tile.rs`) and on the five instantiations of Baracuda's `tile_io`.

---

## `0.146.5` — the U19 census rerun at 0.146.3 with a same-corpus control

Adds a dated section to `docs/census-cuda-walls-2026-12-16.md`: the walker at 0.143.2 and at 0.146.3 run with one tool, one corpus (Baracuda `f3e28d6a`) and the same flags: real instantiations lifted 2041 of 2156 then 2097 of 2156, kernels whose every instantiation lifts 399 then 420. Names the tool deviation and the shas. Docs only.

---

## `0.146.4` — a namespace-qualified call of a helper that returns a vector (U19)

A call such as `hm::hadd2(x[0], x[1])` or `baracuda::hmath::hmul2(a, b)` of a function this source defines that returns a vector (`float2`, `__half2`, `cuFloatComplex`) is the function by its short name, as it already was for a helper that returns a scalar. The vector path did not drop the namespace, so the census kernel `packed` in `tests/helper_instantiation/hmath.cu` declined at its first call. `__hadd2` and `__hmul2` through the qualified helpers run on the oracle (1,2 and 3,4 give 4,6 and 3,8); `__hfma2` is not supported and declines by name. One seeded mutation (the short name dropped) turns both new tests red (`cargo test`, jobs=1).

---

## `0.146.3` — a function template whose `T` is a vector type is deduced from its arguments (U19)

A call to a function template (`template <typename T> T add(T a, T b)`) with no `<...>` now deduces `T` as a vector type (`float2`, `float4`, `double2`, `int2`, `uint4`, `half2`, `__nv_bfloat162`) when an argument is a vector local, an element of a vector pointer, or a `make_<type>(...)` call; the helper may return `T`, declare a `T` local and assign its members. Two different deductions (a vector and a scalar for the same `T`) decline. A helper returning a vector, a vector-typed local from a helper, and the batched ormqr block reduction over `cuFloatComplex` (a shared buffer viewed as complex) are pinned against the launch oracle. Seeded mutations on the deduction arm, the pointer lane guard, the type name, the template guard and the `make_` arm are red (`cargo test`, jobs=1).

---

## `0.146.2` — texture reads in the converter: `cudaTextureObject_t`, `tex1Dfetch<float>`, `tex1D<float>`, `tex2D<float>` (U21)

A `cudaTextureObject_t` kernel parameter lifts to a read-only `F32` buffer parameter of the rank the caller states with `LiftContext::with_texture(name, rank, filter, address)`. `tex1Dfetch<float>` is an indexed load; `tex1D<float>` and `tex2D<float>` are `Stmt::Sample` over that buffer (`tex2D(t, x, y)` reads `[y, x]` of a row-major buffer). Only the clamp address mode lifts. A texture the caller does not describe, another element type, another form, another argument count or dimension, and a floating-point fetch index each decline by name. `LiftContext` gains a field and `TextureSpec` is new; both are additive (`LiftContext` is `non_exhaustive`). Checked against a reference written without the oracle, with seeded mutations on the coordinate order, the filter, the address guard and the rank.

---

## `0.146.1` — ROADMAP states the epilogue design limits and the built part of the texture-read row

The U46 row records the limits that apply to its epilogue forms (a bias stays a stated op input, no planner pass merges one, no staging by reuse, no multiplier folded into a weight operand, no single instruction replacing a separate matmul and normalisation, the scale stays on the accumulator, a TopK or conv epilogue needs its own review). The U21 row now says `Stmt::Sample` is built and what is not: the converter lift and the image query.

---

## `0.146.0` — **BREAKING**: `ContractionExtra::PerRow`, a per-row bias on a lifted contraction

A contraction bias that varies along `M` and is constant along `N` is now a form of its own. The oracle already read it (a full `[M,N]` C with column stride 0, which it reads through physical strides); the lifted kernel did not, because it read a `[N]` bias or a dense row-major `[M,N]` C. `ContractionExtra` gains `PerRow`, a rank-1 `[M]` buffer read at the output row, and `lift_contraction_opdef_with` lifts it. `ContractionExtra` is an exhaustive enum, so a `match` over it needs the new arm. `tests/contraction_per_row_bias.rs` checks the stride-0 C against a reference written without the oracle, the lifted kernel against the oracle bytes, and that the per-column bias of the same values is a different answer.

---

## `0.145.25` — decltype of a scalar local and decltype(auto) lift in a declaration

A declaration `decltype(x) y = e;` of a scalar local `x` now declares `y` with the type `x` has (not `bool`), and `decltype(auto) y = e;` deduces like `auto`. `decltype((x))`, `decltype(auto)` of a parenthesised expression (both reference types), a `decltype` of a `bool` local, and any other `decltype` expression still decline by name. `tests/kernel_body_decltype.rs` runs the forms through the launch oracle and pins the declines.

---

## `0.145.24` — a function declared auto is lifted when its returns have a certain type

A function declared `auto` (no trailing return type) now lifts when every `return` carries a value whose type is certain from the parameters' declared types: a literal, a parameter, a parenthesised expression, or `+ - * /` over those, all of the same type, which must be `int`, `unsigned`, `long long`, `float` or `double`. A return of another type, differing return types, a comparison, a local or a call, and a `return;` with no value decline by name. The deduced type decides the arithmetic (`7 / 2` is `3` as `int`, `3.5` as `float`). `tests/kernel_body_auto_return.rs` runs the forms through the launch oracle, a template `auto` included.

---

## `0.145.23` — template arguments are deduced from a bool and from arithmetic of certain types

A function template called without `<...>` now deduces its type parameter from a `true`/`false` literal, a `bool` local, a parenthesised expression, and `+ - * /` (`%` on integers) over operands of certain types: two of the same `int`/`unsigned`/`long long`/`float`/`double` type, or a `float`/`double` with an `int`. Narrower types, mixed integer widths and signedness, a `bool` operand and comparisons still decline by name, as does a floating `%`. `tests/kernel_body_scalar_deduction.rs` covers the deduced forms through the launch oracle and the declines; four seeded mutations turn it red.

---

## `0.145.22` — a descriptor-only reduction with a unit input axis declines by name

`try_structure_key` and `try_structure_key_token` return `DeriveDecline::AmbiguousReduction` (wire name `AmbiguousReduction`) for an `OpCategory::Reduction` cell whose input has an axis of extent 1 or less and whose reduced axes are not declared: input `[1,8]` to `[1,1]` and `[4,1]` to `[4,1]` have the same operands whether that axis was reduced or not, so the reduced set cannot be recovered from them. Declaring the reduced axes keys as before, and `structure_key` is unchanged. `tests/descriptor_reduction_ambiguity.rs` pins the declines, the descriptors that still key, and the non-reduction control.

---

## `0.145.21` — cpu-c spells a NaN constant by its bit pattern

An `f64` NaN and an `f32` quiet NaN constant now keep their sign and payload in the generated C: they are spelled as a C99 union compound literal over the integer bits instead of the `NAN` macro, whose sign and payload the C implementation chooses. Finite values, infinities and signed zero are unchanged. An `f32` NaN whose payload does not fit the `float` declines by name. `tests/nan_constant_bits.rs` covers each form; a seeded mutation of the payload shift and of the sign bit turns it red.

---

## `0.145.20` — test: conformance round 23 (mutation pass over the lane shuffles behind the AMD cross-lane permutes, U112)

Conformance round 23: the oracle's lane sources for `Shuffle` and `Broadcast` (the statements the U112 permutes are written with). 12 seeded mutants: all killed. One survived the existing tests and is killed by the new `kernel_collective_broadcast_wrap.rs`: a `Broadcast` lane operand reduced by a truncating remainder and an absolute value instead of a Euclidean remainder, which reads another lane for a negative operand (lane `-3` of 32 is lane 29).

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.145.19` — the warp matrix fragment API lifts for one tile, 16x16x16 of half inputs with a float accumulator

`fragment` declarations, `fill_fragment`, `load_matrix_sync`, `store_matrix_sync` and `mma_sync` over a 16x16x16 tile of `half` operands and a `float` accumulator lift onto the existing dense `m16n8k16` f16-in, f32-accumulate atom: `A` is one fragment, `B`, `C` and `D` are two each (the low and high eight columns), and `mma_sync` is two separate `Stmt::Mma`, one per half, so the emitters that already lower that statement lower this too. Loads and stores take a leading dimension and an offset pointer, row- or column-major for the operands and `mem_row_major`/`mem_col_major` for the accumulator, and each lane moves the elements the atom's own map names (the map stays inside the walker). Every other shape, element type, layout argument or use declines by name. `tests/kernel_body_wmma_fragment.rs`: oracle runs against the CPU product in row-major, column-major and mixed layouts with a padded leading dimension and a border that must survive, and the decline cases; six seeded mutations (half offset, row map, layout, a dropped half, the lane stride, the element size) each turn it red.

---

## `0.145.18` — test: conformance round 22 (mutation pass over the weak compare-exchange, U7 and #804)

Conformance round 22: the weak compare-exchange (`Stmt::AtomicCasWeak`, #804) in the oracle. 21 seeded mutants: 17 killed, 4 equivalent (a failed attempt that writes nothing publishes no release, so keeping or taking back its record is the same; two orders of undoing one publisher's single record). Four survived the existing tests and are killed by the new `kernel_atomic_cas_weak_edges.rs`: a mismatch counted as the spurious failure (the failure is the first try that would have stored, not the first try, so a mismatch beforehand must not use it up), the failed-release record not restored (a failed `Release` compare-exchange erased the thread's earlier release, so a reader that acquired it saw a race on data the earlier release did publish; a write after the earlier release stays unpublished), and the spurious-failure memory lost at a barrier.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.145.17` — test: conformance round 21 (mutation pass over the bulk copies into another block or peer, U94)

Conformance round 21: first, the checker and effects of `Stmt::CopyBulkReduce` and `Stmt::CopyBulkCluster` (U94, #707). 36 seeded mutants: all killed. Eight survived the existing tests and are killed by the new `kernel_bulk_peer_effects_and_edges.rs`: `AddFtz` accepted as a reduction in the global table, a reduction into a peer device's write-only buffer accepted, a cluster copy's source taken from any space but Global (a Private or Constant allocation), and five wrong `effects` for the two statements (a reducing copy's destination as a plain write, a plain cluster copy's destination as a read-modify-write, the completion barrier word as a plain write, the cluster copy's source unread, and its `ordering` flag dropped). The new tests assert the exact read, write and atomic sets.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

Also in round 21: the checker of `Stmt::ExternCall` and its memory operands (U105, #715 #748). 33 seeded mutants: 30 killed, 3 equivalent (the `Raw`, `AllocRaw` and "no fixed space" arms of the space rule are unreachable: a byte-addressed, pointer or view place is refused as an operand by the place rule before its space is asked, which new tests pin). Five survived and are killed by `kernel_extern_mem_place_spaces.rs`: a `Peer` place taken as global and a `ClusterPeer` as its allocation's space (both untested as operands), a call with more arguments or more result locals than declared (only fewer was tested), and a tensor-memory cell read by a call.

---

## `0.145.16` — test: conformance round 19 (mutation pass over what a counted for loop's bound may name, #828)

Conformance round 19: the loop-bound invariance rule (#828) gets a mutation pass. 13 seeded mutants: 12 killed, and the 13th is one of a pair that cover each other (a bound member or alias assigned in the loop is found by the member-text check and by the symbol check, so removing either alone changes nothing; removing both is not a mutant the code can be shipped with). One survived the existing tests and is now killed: any `*_cast<` accepted as the conversion the rule looks through (`const_cast` of a name is a call, not a conversion). New tests cover `sizeof` of a memory read in a bound, every refused memory read or call (also inside a `static_cast`), and every assigned form (a name, a member, a member of a member written with or without a space, a reference to it) with the refusal asserted by name.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

Conformance round 20: the I32 source C on an integer-policy contraction (#829) and the float source C of another dtype (#830). 24 seeded mutants: 23 killed, 1 equivalent (the `Int32` sum without its own wrap, since the i32 store wraps it the same). Four survived the existing tests and are killed by new ones: the saturating policy with no clamp at the top of `i32` (the existing data only overflowed downward; a cell with a positive dot product beside `C = i32::MAX` now overflows upward, and `Int32` wraps it), an `I16`, `U32`, `I64`, `I8` or `U8` source C accepted where only `I32` is (each refusal asserted by name), a sum with `Reduced(1)` accepted for `Reduced(0)`, and a float C of the compute dtype converted anyway. That last one had no test: the old assertion compared `lift_contraction_opdef_with_c(.., dtype)` with `lift_contraction_opdef_with`, which calls it with the same dtype, so it compared the function with itself; the new one counts the conversions (one more per C of another dtype, none for the same dtype).

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.

---

## `0.145.15` — test: conformance round 18 (mutation pass over tcgen05.wait and the .pack/.unpack::16b half-words, #806)

Conformance round 18: `tcgen05.wait::ld`, `wait::st` and `.pack::16b` / `.unpack::16b` (#806) get a mutation pass. 32 seeded mutants: 27 killed, 4 equivalent, 1 not killed. Eleven survived the existing tests, and the new `kernel_tcgen05_wait_and_pack_edges.rs` kills them: a completed load logged as a write at its wait (two warps loading the same cells are no race), the load count of a cell cleared by one thread's wait instead of one per load, a split shape's column offset doubled or dropped under `pack` (the existing split case had an offset of 0), a negative half leaking its sign into the high half of the cell, and every packed register-side type rule (the old refusal test used a kernel that was ill formed for another reason, so it passed whatever the rule said; the new one is well formed except for the rule and asserts the refusal by name).

The four equivalent: the zeroing of bytes above the low half (a 16-bit target reads only its two bytes), the narrowing of a packed load (a `u32` stored into a 16-bit element truncates to the same half), and a wait that keeps its list of cells (the list is gone after any barrier and the oracle runs a thread's phase to the barrier before another's, so no second wait can reach a cell another thread loaded in between). The one not killed is `wait::st` logging its write to the race detector as a read: the same cell's write is also logged when the store issues, and a schedule that separates the two by a barrier while keeping the other warp's read unordered after the wait could not be built with the oracle's run order.

---

## `0.145.14` — test: conformance round 17 (mutation passes over namespace aliases, using directives, template defaults and struct operators, #866 and #861)

Conformance round 17. Namespace aliases and `using namespace` directives (#866) and a template default that names an earlier parameter: 14 seeded mutants, 13 killed, 1 equivalent (an alias definition always carries its `=`, so a check for it cannot fail). Two survived the existing tests: a path accepted when it only ends a declared namespace's path (`hmath` for `baracuda::hmath`) and one accepted when it only begins one (`baracuda::hm`). New tests accept the exact path with and without a leading `::` and refuse both near-misses, each refusal naming its statement kind.

Struct comparison operators and struct values returned by a call (#861): 21 mutants, 17 killed, 4 equivalent (a type named by the declaration reaches the same code as `auto`, `auto x = 5` is declined before the call form is read, a recursive operator is stopped by the depth guard with the same message, and a non-identifier argument finds no symbol either way). Thirteen survived the existing tests, which only exercised `<` and `!=` through one sort: `>` and `==` dropped, a struct's own `operator!=` ignored in favour of `!(a == b)`, `<=` accepted, two different structs compared, member operands, a call that returns another struct, a second declarator, and an operator with a second parameter. New tests pin each with C++ values and refusals named.

---

## `0.145.13` — test: conformance round 16 (mutation passes over the E4M3 byte widening, the bfloat162 element lane type and the int constant folder, #861, #863 and #866)

Conformance round 16. The `__nv_cvt_fp8_to_halfraw` widening (#861) and the lane type of a `__nv_bfloat162` memory element (#863): 14 seeded mutants, 11 killed, 3 equivalent (the widening is exact, so its rounding mode and the float-or-half tag of its result carry no value; a one-lane `__nv_bfloat16` element declines the same way under either lane type). Four survivors of the existing tests are now killed: a signed byte accepted as the storage byte, a third argument ignored, the widening's half type (seen only without a `__half(..)` wrapper in between), and the pointer read for the lane type leaving its statements behind (an atomic in the base ran twice).

The `int` constant folder of a template argument (#866) is checked against an independent evaluator over 160 generated expressions (precedence, left associativity, unary signs, truncating `/` and `%` of negative operands) plus the edges of `int`: 20 mutants, 19 killed, 1 equivalent (an unclosed parenthesis never reaches the folder, the parser refuses the template argument first). Two survived the first draft of the tests (negating INT_MIN, an operand that is not an `int` beside a result that is) and are now killed.

---

## `0.145.12` — test: conformance round 14 (mutation passes over pointer comparison and tcgen05.fence, #818 and #810)

Conformance round 14: pointer comparison (#818) is tested for what counts as one memory: two buffer parameters passed the same caller buffer compare equal, a pointer into another block's copy of an allocation is neither the allocation, nor another rank's copy, nor another allocation's copy, and pointers to 2-byte and 1-byte elements compare by element while a 4-bit pointee is refused by name. `tcgen05.fence` (#810) is tested in a branch only some threads take and in a loop with 2-byte stores, and the serial C refuses it by name on both sides. 21 seeded mutants: 20 killed, 1 unreachable (a silent drop of the serial C refusal fails to compile on the exhaustive match). The pointer comparison's memory key (aliased parameters, peer rank and allocation) had four survivors before these tests, all killed now.

Conformance round 15: `tcgen05.ld.red` min/max (#808) is tested with `.pack::16b` refused in its own words, every 2-byte and 1-byte tensor element refused before the `.red` rule, and a result allocation of no elements or a launch-time size refused by the generic allocation rule that comes first. `wgmma` on one-bit operands (#808) is tested rule by rule: A in registers, a B type (including A's own), satfinite and either operand's layout in either major each refuse with the b1 rule's own words, where the old checks asserted only that something refused. 34 seeded mutants: 31 killed, 3 equivalent by reading (a zero-extent or launch-time `.red` result allocation is refused by the generic allocation rule first, and the b1 fragment length is read only on the register-A path that b1 refuses). The b1 rules had six survivors before these tests.

---

## `0.145.11` — a block-local `namespace x = a::b;` of a namespace the source declares lifts

A `namespace alias = path;` statement inside a kernel or helper body is accepted when `path` is a namespace the source declares; it names no new scope, so a call through the alias reaches the function by its short name, and a name declared in two namespaces still declines as it does for the full path. An alias of a namespace the source does not declare still declines by name (`namespace_alias_definition`). `tests/kernel_body_namespace_alias.rs`: an oracle run through the alias, the unknown-namespace refusal and the two-namespace refusal; one seeded mutation (accepting any alias) turns it red.

`template <int N, bool B = N>` (on a kernel and on a helper) takes `B` from `N`; before, the default's `N` was unresolved and the kernel declined. A decimal `int` constant expression as an explicit template argument (`g<2 + 2>`, `g<(8 / 2)>`) is read by its value when a specialisation could be the one called, so `g<2 + 2>` selects `g<4>`; operands and results must fit `int`, and a name, a hex literal or a comparison stays undecided and declines, as before. The old test that pinned `g<1 - 1>` as a decline now pins its value (`kernel_body_template_values.rs`); `kernel_body_template_forms.rs` runs all three forms on the oracle, and four seeded mutations (the folder, the default substitution on each of its two paths, the `int` fit) each turn it red. ROADMAP rows U9c, U9e, U19, U75, U77, E1 and E2 updated to the current state, in public wording.

---

## `0.145.10` — `__low2float` and `__high2float` of a `__nv_bfloat162` memory element read it as bfloat16

`__low2float(x[i])`, `__high2float(x[i])`, and the `half`/`bfloat16` lane extractions, taken straight from an element of a `__nv_bfloat162*` buffer now read that element as two bfloat16 lanes instead of declining with "a read of a 2-lane Bf16 vector as a 2-lane F16 vector" (an element bound to a local first already lifted). A `__half2*` element still reads as half. `tests/kernel_body_half2_vectors.rs` pins both; one seeded mutation (the buffer type test) turns it red.

---

## `0.145.9` — a byte reads as `Fp8E4M3FN` (`Bitcast`), and the lifter takes struct values through calls and comparison operators

**`Bitcast` between a byte and `Fp8E4M3FN`.** `check_bitcast` accepts `U8` or `I8` to `Fp8E4M3FN` and back as a plain
reinterpretation of the eight bits (no arithmetic, no rounding, no narrowing); every other width pair and `Fp8E5M2` stay
refused. The interpreter reads all 256 patterns through `Cast` to `F32` exactly as an independent OCP E4M3 decode does
(`tests/kernel_bitcast_fp8_e4m3.rs`); `cpu_c` has no 8-bit float, so it declines the kernel by name
(`tests/kernel_bitcast_fp8_declines.rs`).

**Lifter.** `__nv_cvt_fp8_to_halfraw(byte, __NV_E4M3)` lifts as one `Cast` of the byte reinterpreted as `Fp8E4M3FN` to a
half (`__half_raw` reads as a half, `__nv_fp8_storage_t` as a byte); another format, a non-byte argument and the narrowing
conversions decline by name. A function returning a struct by value (its `return`s copy into one result instance),
`auto x = f(s)` of such a call, a call of a sibling method with no object (`as_float()` inside a method), and `<`, `>`,
`==`, `!=` between two instances of a struct that defines the operator (`!=` as `!(a == b)` when it defines none) now lift.
Overload resolution and template deduction read a struct argument by its struct. A float zero in an integer-compute kernel
is the integer zero converted, not a bare float constant. Verified by `tests/kernel_body_fp8_struct_sort.rs`: the decode of
all 256 patterns, and ranks (NaN, signed zeros, subnormals, numeric against bitwise order) against an independent reference.

---

## `0.145.8` — test: conformance round 13 (mutation pass over __hadd2, __hsub2 and __hmul2, #860)

Conformance round 13: `__hadd2`, `__hsub2` and `__hmul2` (#860) are checked against an independent reference that computes each lane exactly in f64 and rounds to nearest even with its own bit arithmetic: 4096 lanes per operation and per 2-byte type (half and bfloat16), with the subnormal, overflow and exponent edges over-represented, all bit-identical. That tests the lift's claim that working a lane at f32 and narrowing equals the 2-byte operation's own rounding. Also nested calls, a lane taken straight from an arithmetic call or from a pack call inside one, and the declines by name (wrong argument count, mixed lane types, a result into another lane count or type). 22 seeded mutants of the lift, 21 killed, 1 equivalent by reading (first versus last argument for the lane type: matching types agree and mixed types decline with the same message).

---

## `0.145.7` — CI

The `deny` job's cargo-deny action is repinned to the fix that restores the Docker action's `--all-features` default (coderipper 0.52.7); the job name, the checks and `deny.toml` are unchanged.

---

## `0.145.6` — test: conformance round 12 (mutation pass over the half2 and bfloat162 lift, #858)

Conformance round 12: `__half2` and `__nv_bfloat162` (#858) are tested at the rounding tie, the half subnormal, the overflow tie, a NaN and a signalling-NaN payload, through the vector conversions in both directions, the bfloat16 halves pack, and a lane extraction straight from a packing call; the three-lane 2-byte types and a four-lane vector from a two-lane pack decline by name. 23 seeded mutants of the lift, 23 killed. A lane extraction straight from a bfloat162 memory element (`__low2float(x[0])`) declines by name today and is pinned as that.

---

## `0.145.5` — feat: `__hadd2`, `__hsub2` and `__hmul2` on `__half2` and `__nv_bfloat162` lift as two scalar operations

Each lane is widened to f32, operated on, and narrowed back to the 2-byte type, which equals the 2-byte operation's own rounding for `+`, `-` and `*`. The result is two plain lanes; no packed instruction is implied. `__hfma2` and the packed comparisons still decline by name. Additive; no existing lifted kernel changes.

---

## `0.145.4` — test: conformance round 11 (mutation pass over the pointer-to-struct local, #856)

Conformance round 11: a pointer-to-struct local (#856) is tested with 2-byte and 1-byte members, a 6-byte element, a subtracted offset, a cast over another layout's bytes and a lambda inside a loop; 15 seeded mutants of the local's lift, 14 killed, 1 equivalent (a range-for loop is declined before the declaration is reached).

---

## `0.145.3` — feat: `__half2` and `__nv_bfloat162` lift as two-lane vectors of 2-byte values, with the packing calls and lane extractions

`__half2` and `__nv_bfloat162` are accepted as vector types (two 2-byte lanes held as two scalar lanes, in locals, parameters and memory). `__floats2half2_rn`, `__floats2bfloat162_rn`, `__halves2half2` and `__halves2bfloat162` pack two values; `__low2float`, `__high2float`, `__low2half`, `__high2half`, `__low2bfloat16` and `__high2bfloat16` take a lane; `__bfloat1622float2` and `__float22bfloat162_rn` convert lane-wise like their half counterparts. Packed arithmetic intrinsics (`__hadd2` and the like) still decline by name. Additive; no existing lifted kernel changes.

---

## `0.145.2` — test: conformance round 10 (mutation passes over #819, #848, #849)

Tests only; no source change. Mutation passes, each mutant applied alone with the named test files run: the tcgen05.ld spcompress form (#819: 25 run, 24 killed, 1 equivalent behind the generic zero-extent refusal), the token field 8 spelling and the zero-extent further K axis (#848: 11 of 11), and the pointer-to-struct parameter (#849: 31 run, 29 killed, 2 unreachable: a layout field of count 0 is refused when the layout is stated, and an address-of struct element reaches the walker only as invalid C). The gaps found are now pinned: a tie at the spcompress cut keeps the lower column; the lowercase hex digit f of field 8 and a further K axis of extent 1; array fields of 2-byte and 4-byte elements move at their own offsets and leave padding alone; a layout that names another count or element type than the member declines on the read and the store; a struct read from a pointer to another struct declines; a two-lane vector field declines; a half field alone makes the kernel float arithmetic; and any other write to a laid-out buffer (a branch, an else, a loop, an atomic) is refused.

---

## `0.145.1` — feat: a pointer-to-struct local, fixed at its declaration, from a caller-laid-out pointer parameter plus an element offset

`const S* row = x + r * n;` and `S* p = y + 1;` now lift when the caller stated `S`'s layout (`LiftContext::with_struct_layout`) and `x`/`y` is a pointer-to-struct parameter. The local names the same byte buffer at `offset * size`, so `row[i]`, `*p` and `p->f` read and store through the layout route exactly as the parameter does, and the write guard counts those stores. Nothing is derived: a pointer re-pointed after its declaration (`p += 1`, `p = q`), one declared without a value, one that starts anywhere else, a pointer to a pointer, and a local passed to a callee decline by name. Additive; no existing lifted kernel changes.

---

## `0.145.0` — **BREAKING**: the checker refuses a bare float constant in an integer-compute kernel by name (`KernelError::FloatConstInIntegerKernel`)

Tests: a bare float constant used as a buffer coordinate or a stored value in a kernel whose compute type is an integer.

`check_kernel` admitted `ScalarExpr::Const` (a float literal) in a kernel whose compute type is an integer, as a buffer coordinate or a stored value, and the oracle then declined it as an integer expression outside its subset. The checker now names it; the literal there is `ScalarExpr::ConstInt`. A float-compute kernel already refused the same literal as a coordinate. A kernel that carried such a literal and passed the checker is now refused at the checker; none of them could run.

---

## `0.144.8` — test: the Baracuda write-slice and FFT scale kernels, instantiated over byte-width and complex structs, run through the pointer-to-struct path

`write_slice_byte_kernel` over a 1, 2, 4 and 16-byte blob and `scale_inplace_c32` / `scale_inplace_c64` (single and double precision) lift with the caller's own struct layout and run in the oracle against hand-worked bytes. No lifter change.

---

## `0.144.7` — CI

The `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (cargo-deny 0.20.2, SHA-256 checked, no Docker Hub pull, which throttles) instead of the EmbarkStudios Docker image. The job name, the checks and `deny.toml` are unchanged.

— lane: coderipper

---

## `0.144.6` — test: conformance round 8 (the last two open mutants of the tcgen05.cp unicast walk, #836)

Tests only; no source change. The unicast tcgen05.cp walk now has 12 mutants run, 10 killed and 2 equivalent (the bound filter, whose out-of-bounds store traps one step later with the same error). The last two gaps are pinned: a tensor allocation of other than 32 columns moves each lane to its own columns (the lane stride is the allocation width), and a copy before the tensor allocation or after its release is a tensor-memory misuse and nothing else.

---

## `0.144.5` — test: conformance round 7 (mutation passes over #845, #836, #822, #812, #823, #825)

Tests only; no source change. Mutation passes over six merged forms, each mutant applied alone and the named test files run: the typed read through a byte pointer (#845: 14 run, 13 killed, 1 behind the checker), the tcgen05.cp unicast walk (#836: 12 run, 8 killed, 2 equivalent, 2 open on a destination of other than 32 columns and a non-Tensor destination), the weak compare-exchange failure order and the standalone mbarrier arrive-drop (#822 and #812: 16 of 16), the bulk-store read wait (#823: 11 of 11) and the 1-D bulk prefetch (#825: 7 of 7). The gaps found are now pinned: a byte read through a pointer to a wider pointee, through a shared allocation and through a cluster peer (refused by name), and each pointer rule refused in its own words; a spurious weak compare-exchange failure taking the failure order rather than the success order; a second read wait not ending an already released source again; a prefetch size counted in bytes for every element width; and a prefetch source naming no buffer or the wrong rank.

---

## `0.144.4` — feat: a pointer-to-struct kernel parameter with a caller-stated layout is a byte buffer read and written in place

`S* p` (or `const S* p`) for a struct `S` whose layout the caller gave with `LiftContext::with_struct_layout` becomes a byte buffer. `p[i].f`, `p[i].f[k]`, `*p`, a whole struct read into a local (`S v = p[i];`), a whole struct stored (`p[i] = v;`, `d[i] = s[j];`) and a field or array-element store (`p[i].f = e;`, `p[i].f += e;`) lift. The walker derives no layout: a struct pointer with none, a field the layout lacks, a vector field moved whole and a compound assignment to a whole struct decline by name. Padding bytes are not moved. A buffer written through its layout is written only that way: a store by any other route into the same buffer (a cast pointer, a pointer decayed from an array field) is refused.

---

## `0.144.3` — fix: field 8 of a token takes only `x` and two lowercase hex digits, and a further K axis of extent 0 declines as ContractionAxisInvalid

The reader accepted `x3`, `x003`, `x+3`, `xA` and `x0A` for a reduced-axis set and re-spelled them on output, so one set had several accepted spellings and a token did not round-trip byte for byte. It now declines each as unrecognized (KISS-CLASSIFY-6.7-0005). A further K axis of extent 0 declined as out of scope; it now declines with the clause's named decline (KISS-CLASSIFY-6.6-0023a).

---

## `0.144.2` — test: conformance round 6 (mutation passes over #834, #824, #840, #842, #839)

Tests only; no source change. Mutation passes over five merged features, each mutant applied alone and the named test files run: the block-SPMD tile program lowering and interpreter (#834: 38 of 39 killed, 1 equivalent), the 1-bit tile atom picker and word popcount (#824: 24 of 27, 3 equivalent), tcgen05.cp with and without decompression (#840: 30 of 30), the half-precision atomic max, min and multiply helpers (#842: 24 of 24), and the union temporary as a bit cast (#839: 11 of 17, 6 equivalent or unobservable). The gaps found are now pinned: an unsigned subtraction in tile-program offsets, an atom picked for an unlisted row count, unequal dot-product sides, tcgen05.cp over 1-, 2- and 4-byte sources with a start index counted in elements and a decompression that never reads a packed word's padding, a wider operand rounded to the element type before a half atomic combine, the loop's swap being relaxed and device-scoped behind the no-change exit, and a union write of another type or with two designators declining by name. The oracle's byte-offset and element-index handling was read on every sized path of tcgen05.cp and found correct.

---

## `0.144.1` — feat: a multi-output elementwise op may carry a layout view, a runtime base offset, a gather or a scatter (the four plan gates are lifted)

The plan gates at `plan/views.rs` refused a second output on an op with a viewed input, a runtime base offset, a gathered input or a scattered write. The reference evaluator already walks every output over one set of reads, so the refusals are removed and the evaluator is covered by tests: a transposed view, a runtime offset, a gather and a scatter, each with a second output stated on the op, in 2-byte and 4-bit elements as well as 4-byte ones. One index is resolved per iteration and every output reads or stores at that address; the out-of-range policy is unchanged. The kernel lift and the serial C emitter keep declining a multi-output op by name.

---

## `0.144.0` — **BREAKING**: `Place::PtrBytes`, a typed read through a byte pointer, and a `void*` field of a struct parameter (U107)

**Breaking (IR):** a new `Place` variant, `PtrBytes { local, byte_offset, elem }`, is the `elem`-typed value at a byte offset past the pointer in `local`. Only a plain `Load` takes it; a store, a masked access, an atomic and a copy through it are refused by name, and every emitter declines it by name. The offset is added as written, never masked, rounded or aligned: a misaligned or out-of-range read is a typed trap. `unpopped-convert` lifts a `void*` field of a by-value struct parameter as a byte pointer the launch binds to a byte buffer and an offset (`KernelArg::Ptr`), and a read of it through a cast (`(const float*)s.src`) as that place.

---

## `0.143.20` — docs: ROADMAP rows U117-U120 record the held and declined tcgen05 forms

Four ROADMAP rows name the tcgen05 forms that are not built and the wait on each: `.ws` (declined by name), `.kind::ti16` and `.decompress::lut::b` (held, PM decision) and `.4x256b` in the interpreter (no source read places the rows). No code changes.

---

## `0.143.19` — feat: the half and bf16 atomic max, min and multiply helpers of the Baracuda kernels lift (U19)

`max`, `min` and `mul` on `__half` and `__nv_bfloat16`, the compare-and-swap helpers beside the add helper, lift as a loop on the element's own 16 bits: read it, combine in `f32` as the helper does (`fmaxf`, `fminf`, the product), round once to the element type, stop if nothing changes, else compare-and-swap. A NaN operand is dropped by `max` and `min` as `fmaxf` and `fminf` drop it, unlike the IR's float atomic `Max` and `Min`, which keep it. Only the helper's own bodies are recognised.

---

## `0.143.18` — additive: `Stmt::Tcgen05Cp` decompression (`unpack`) is interpreted

The oracle now runs `Tcgen05Cp` with `unpack: Some(From4Bit | From6Bit)` for the unicast `.128x256b` and `.128x128b` shapes at `.cta_group::1`, through the unswizzled and the swizzled K-major walk. Each packed 16-byte shared-memory word expands to one 16-byte tensor-memory word (PTX ISA 9.5 Figures 197-201): a 4-bit element `S E2 M1` becomes the byte `00 S E2 M1 00`, a 6-bit element becomes `00` followed by its six bits; element 0 is the lowest bits (the repo's reading of the figures, `docs/design-wgmma-descriptors.md` 5n). `Tcgen05CpUnpack` gains `element_bits` and `data_bytes`. `.4x256b`, every multicast shape, `.cta_group::2` and every `.ws` form stay refused or declined by name. Verified by tests whose expected cells are computed bit by bit from the figures, including a swizzled-source case; a mutation of the 4-bit shift turns the test red.

---

## `0.143.17` — test: the half-atomic helper recogniser and the struct-parameter array ladder

A block comment inside the helper keeps it recognised, and the same text as a member function is not recognised; the 320-element bound and the index ladder (split point, upper-half base, leaf, out-of-range read) are each pinned by a test. An F32 source C on an F32 contraction is checked to lift.

---

## `0.143.16` — test: independent checks of block-scoped aliases, loop bounds above the counter's range and pointer-derived barrier uniformity

Oracle-value tests of a block alias in an `if`, an `else`, a loop body, three nested blocks, a struct alias's static members and an inlined callee; of counted loops whose bound is above the counter's maximum (each leaves early, so C's count is known); and of barriers under an integer or comparison made from an offset or selected pointer.

The spaces a launch can bind (Global and Constant), the element type and role of the buffer a binding names, the pointer's own local, and a `restrict` buffer named by a pointer or by a struct's pointer field.

Sources of one-, two- and four-byte elements read as the same bytes; the narrow shape fills four columns and no more; the destination's column bound is exact; the source index moves the walk; the source needs its proxy fence and is in flight until the commit; a source of elements wider than 32 bits and a two-block copy are refused by name.

The interpreter's unicast `tcgen05.cp` copies a source of two-byte elements (`u16`, `f16`, `bf16`) as the same bytes as a source of one-byte or four-byte elements.

---

## `0.143.15` — test: a struct parameter of 320 fields lowers to serial C and agrees with the interpreter

The serial C emitter has no size limit of its own on a struct parameter, so the walker's array bound (320) is not narrowed by it; a test pins that the first, middle and last fields are all spelled, and compares the compiled C with the interpreter where a C compiler is present.

`U<A, B>{ .a = v }.b` over a union whose members are scalars of one size is the bits of `v` read as `b`, so the `reinterpret_as_uint` and `reinterpret_as_fp` helpers lift, deduced or explicit. A union variable, unequal sizes and non-scalar members still decline by name. A class or union template's argument list in a function body no longer stops deduction of the function template (only function-template argument lists name specialisations).

---

## `0.143.14` — test

Kernels the converter lifts from C (a vector local from `auto`, a helper returning a vector, a braced scalar, a vector kernel parameter, a local array of structs) now also run through the serial C emitter and must leave the interpreter's bytes. A vector element of a pointer parameter lifts to a byte-offset access, which that emitter declines by name; that decline is pinned.

The three host-compiler helpers the lifted-kernel differential uses are copies in `unpopped-convert/tests/support/`, so no test reads a file outside its crate.

The serial C emitter's refusals of the newer statements (weak compare-exchange, pointer comparison, hardware counters, `mbarrier.arrive_drop`, the bulk-store group, every tensor-memory form, a shared pointer array) are now tested on the checker-admitted fixture of each statement, so the refusal is the emitter's own. Pointer comparison and the weak compare-exchange are refused for their `Bool` result local, before the statement itself is reached.

`permlanex16` on 64 lanes is pinned row by row (0 with 1, 2 with 3) in the lane-map tests. The pairing is still the table's inference, not something a device was asked.

A mutation pass over the checker and interpreter rules added since the first audit (pointer comparison, `.spcompress`, `mbarrier.arrive_drop`, the bulk prefetch) found rules no test depended on. Each now has a test whose failure names the rule: the spcompress refusals are matched by their own message instead of "any error", a dropped arrival is shown to publish what its thread wrote and to complete a phase, and the prefetch's source space and size are pinned.

The pointer group's checker rules (pointer arguments, pointer parameters, the cluster-shared `Peer` expression, shared pointer arrays, struct pointer fields) had tests that accepted any error; each rule is now pinned by its own message on a kernel that otherwise checks, and pointer equality is pinned across allocations and across blocks.

The integer source C (`Reduced(0) + Input(i)`) now has tests for its index bounds, its left-hand side and a rank-1 `[N]` C, and a `static_cast` in a loop bound is pinned against calls whose names merely begin like it and calls inside a cast.

The block-level tile program (lowering and checker) is pinned for subtraction, a masked load's fill value, and the refusals of a non-`f32` store, non-`u32` offsets and a mask that is not a predicate.

The 1-bit tile multiply (`B1` `TileMma`) is pinned for its atom picker (shape, operation, name, operand shapes) and for 32-bit wrap of the accumulated sum.

A mutation pass over the U94 bulk-copy checker and the bulk-store oracle found rules no test depended on: a cluster copy's size (a whole number of 16 bytes, not empty), its matching element types, and the end of a bulk store's destination run. Each now has a test that fails when the rule is removed or shifted by one.

The same pass over the memory operands of `ExternCall` (U105) found that a read operand's buffer role was not held by any test; it is now, and so is a read wait followed by a full wait on a bulk store.

---

## `0.143.13` — feat: the oracle interprets the swizzled K-major source of `tcgen05.cp` (U61)

The unicast `tcgen05.cp` meaning (`.128x256b`, `.128x128b`) now takes a swizzled K-major `Canonical` source (32, 64 and 128 byte), through the same walk and `Swizzle<B,4,3>` XOR as the matrix descriptors of `Wgmma` and `Tcgen05Mma` (design notes 5c, 5m). An MN-major source is refused by name. Verified in `tests/kernel_tcgen05_cp_meaning.rs` against offsets computed independently from the formula, with a control that a swizzle changes the result.

---

## `0.143.12` — fix: a type alias ends at the end of the block, or the inlined function, that declares it

A `using X = T;` or `typedef T X;` in a block, a loop body or an inlined callee is now given back at the closing brace, so a later use of `X` means what it meant before the block.

`for (int i = 0; i < n; ++i)` with an unsigned or wider `n`, and `for (unsigned i = 0; i < n; ++i)` with a 64-bit `n`, now compare in the common type as C does; a bound of the counter's own range, and a constant that fits, keep the counted form.

A pointer local is as thread-dependent as the expression that set it, and the integer `PtrToInt` makes of it and the predicate `PtrCompare` makes of two are as thread-dependent as the pointers; a barrier under control that tests one is refused like any other.

---

## `0.143.11` — feat: the oracle interprets the unicast `tcgen05.cp` shapes (U61)

`Stmt::Tcgen05Cp` was checked and never interpreted. The oracle now gives `.128x256b` and `.128x128b` (one block, no decompression, an unswizzled K-major `Canonical` source) the meaning read in design note 5m: lane `8 i + r` receives the 16-byte words at byte offsets `16 r + i*SBO + c*LBO`. Source reads are proxy-fenced and marked as a `Tcgen05Mma`'s are; the destination cells are logged writes, so a reader needs the commit acquire. The swizzled walk, `.cta_group::2`, decompression, `.4x256b` and the multicast shapes are refused by name. Verified in `tests/kernel_tcgen05_cp_meaning.rs` against values computed from the formula, with a different-offsets control.

---

## `0.143.10` — feat: b1 `TileMma` lowering via the `.b1` atom and scalar-word popc (U75)

`TileMma` on `b1` operands now lowers through the `mma.sync` `.b1` atom (`.and.popc` and `.xor.popc`), the wgmma `.b1` atom, and the scalar-word popcount sum per C element (`mma_b1::b1_tile_atom`, `b1_word_popc_dot`). Forms the ISA does not name stay refused by name. Verified by the oracle against the bit-serial sum (`mma_b1` unit test, `tests/kernel_tile_b1.rs`).

---

## `0.143.9` — test: a float or double buffer read and written through a `cuFloatComplex*` or `cuDoubleComplex*` pins its values

The four census instantiations that once declined at a `reinterpret_cast` to `cuFloatComplex*` lift; three oracle tests pin that element `i` of such a pointer is the lane pair `(2i, 2i+1)`, for a `reinterpret_cast`, a C cast and a const read.

Section 5m of `docs/design-wgmma-descriptors.md` records how a copy source in shared memory is walked as a K-major canonical layout, with line citations into the pinned CUTLASS commit; ROADMAP U61 no longer says it is blocked on that read.

---

## `0.143.8` — feat: a block-level `TileProgram` and its lowering to a thread kernel (U65 option B, first slice)

`unpopped::tile_program` adds a block's program over tiles of one length (element-wise operations, `where`, masked load and store, a whole-tile `sum` with a stated tree order), a checker, an array interpreter, and `lower_block_spmd`, which returns an ordinary `KernelFn`; the lowered kernel on the launch oracle equals the interpreter. `dot` and `trans` decline by name. Additive: no existing type or emitter changes.

---

## `0.143.7` — the Baracuda half-precision atomic add helper lifts as one atomic add (U19, U115)

The C walker lifts a call of the Baracuda `add<__half>` or `add<__nv_bfloat16>` helper, a 32-bit compare-and-swap loop on the word containing the 16-bit element reached by masking its address, as the one `AtomicRmw` `Add` on the `F16` or `Bf16` element it stands for; the integer address, the mask and the loop do not appear in the lifted kernel. Only those two bodies, word for word with comments and white space aside, are recognised: a near miss is lifted as written, and a general compare-and-swap loop is not recognised. The float-band rule of `AtomicRmw` applies (accumulation order is unspecified). Covered by `kernel_body_half_atomic_add.rs`.

The C walker flattened an array field of a by-value struct kernel parameter up to 64 elements; the limit is now 320, the size of the block tables of the multi-tensor optimiser kernels. A runtime index selects the element through a balanced `Select` tree (depth the log of the length) in place of a linear ladder, so a 320-element array lifts in about 70 ms (a linear ladder took about 360 ms and overflowed a 2 MB stack when evaluated). An index outside `0..n` still reads zero. An array past the bound still declines by name. Covered by `kernel_body_param_array_large.rs`; `kernel_body_param_arrays.rs` moves its boundary test to 320/321.

---

## `0.143.6` — docs: stale ROADMAP rows brought up to date, and the U19 census wall list

Rows that built work had left stale (U37 `__tanf`, U70, U104, U107, the header read note) now say what is built; the pointer-group design note marks its built pieces; a row U116 records the multiprocessor-count read and its scope; `docs/census-cuda-walls-2026-12-16.md` records what still declines in the CUDA corpus census, with its ref.

---

## `0.143.5` — a pointer parameter of a launched entry function, bound at launch (U19, U23)

A `ParamKind::Pointer`, or a pointer field of a struct parameter, in a stated `Global` or `Constant` space is now accepted on a function nothing calls. The launch binds it with the new `KernelArg::Ptr(parameter, element_offset)`: the buffer parameter it names and an element offset into it, which must be a buffer of the pointer's element type whose role allows the pointer's role. Nothing is placed or chosen from the space, and a `Generic` pointer is still refused. The oracle builds the pointer value from the pair; a pointer to a `restrict` parameter is refused like a pointer-array element. Covered by `kernel_entry_pointer.rs`.

The C walker lifts a `T*` or `const T*` field of a by-value struct kernel parameter to such a pointer field (`const` is read-only, otherwise read-write; a pointer to a struct still declines, and no longer flattens as a nested struct by value). A pointer in any space but `Global` or `Constant` is refused on an entry function.

---

## `0.143.4` — a float source C of another dtype than D (CUTLASS 31, CUDA 44)

`lift_contraction_opdef_with_c(op, dtype, extra, c_dtype)` lifts a float contraction whose extra inputs (the `[N]` bias or the `[M,N]` C) are stored in `F16`, `BF16`, `F32` or `F64` while the compute dtype is `F32`/`F64`: each is loaded in its own dtype and cast to the compute dtype where the epilogue reads it. The oracle already read an extra input in its own dtype and the structure key already carries each operand's dtype, so the op, the plan, the key and `OpAttrs` are unchanged (board 521 B: C is an ordinary extra input). `lift_contraction_opdef_with` is the `c_dtype == dtype` case. Verified by `tests/contraction_float_source_c.rs`: an `F32` contraction with an `F16`, `BF16` and `F64` C, the oracle against a reference written from the `half` codec, and the lifted kernel against the oracle (tolerance mode, 4 ulp). A compute dtype distinct from the accumulator and output stays open.

---

## `0.143.3` — an `I32` source C on an integer-policy contraction (CUTLASS 31, CUDA 44)

An `I8`/`U8` contraction under `AccumSpec::Int32` or `Int32Sat` now takes the epilogue `Reduced(0) + Input(i)`, with `Input(i)` an ordinary `[M, N]` `I32` extra input: no role hint, no key coordinate, no `OpAttrs` field, no key change. `Int32` wraps the sum to 32 bits, `Int32Sat` clamps it. A C of another dtype or any other epilogue is still `IntegerPolicyMismatch`, now naming which. `tests/contraction_int32_source_c.rs` pins it; the float case (`contraction_full_c.rs`) and the kernel layer (`kernel_gemm_mixed_dtype.rs`) were already covered.

---

## `0.143.2` — added

A `static_cast<T>(x)` in a counted `for` loop's bound or step lifts: it is a conversion of `x`, checked as `x` is, not a function call. A loop whose bound or step calls a function, or casts a variable the loop assigns, is still refused. Verified by `tests/kernel_body_loop_cast_step.rs`.

---

## `0.143.1` — a buffer access clamped to a record count is already expressible (Mojo 11)

The record-count range of an AMD-style buffer resource (a load past the count reads zero, a store past it is dropped, no fault, the count may be less than the buffer) is `Stmt::MaskedLoad` with a zero fill and `Stmt::MaskedStore` under the mask `index < records`. No statement is added. `tests/kernel_buffer_record_range.rs` pins it with controls, and `docs/design-u113-opaque-descriptor.md` records what stays unbuilt: the descriptor as a stored or selected value, and its flags.

— lane: unpopped-leaves

---

## `0.143.0` — **BREAKING**: `ParamKind::Pointer`, `CallArg::Ptr`, pointer parameters of called functions

A called function may take a pointer: `ParamKind::Pointer { elem, space, role, local }` (built with `Param::pointer`) binds the pointer local `local`, and a call passes the caller's set pointer local as `CallArg::Ptr`. The parameter states the element type, the space the pointer is declared in (never `Generic`) and what the callee does through it; `check_module` checks that the argument's local has the same element type and space and that every base it may name allows the role. Effects of the callee land on what the pointer names, two pointer parameters into one buffer compare equal, a function nothing calls may not declare one, and a callee never sets its own. A pointer comparison is allowed in a called function. `unpopped-cpu-c` declines a call with a pointer argument. Verified by `tests/kernel_ptr_call.rs` (mutants removing the role check and the aliasing comparison are caught).

A pointer local (and a pointer parameter, struct field or shared-array element) may be declared in the new space `MemorySpace::ClusterShared`, which names the `Shared` memory of another block of the launch's cluster. `PtrExpr::Peer { from, rank }` makes one from a set pointer into a `Shared` allocation and a block rank (`x` fastest, as `Place::ClusterPeer`'s `block`); the launch must name cluster dimensions. The checker keeps the allocation and no rank; the interpreter keeps the rank beside the base and offset (`PtrBase::Peer`), so an access through the pointer is a `Place::ClusterPeer` access, ordered as any other (a `Cluster` barrier or cluster-scope release and acquire), and a rank outside the cluster traps when the pointer is used. No integer address of such a pointer exists (`Stmt::PtrToInt` refuses it), no allocation is declared in the space, and a `Generic` pointer does not take it. `unpopped-cpu-c` declines it. Verified by `tests/kernel_ptr_cluster_space.rs`.

A pointer array local (`LocalDecl::pointer_array`) listed in `KernelFn::shared_pointer_arrays` (built with `KernelFn::with_shared_pointer_array`) is one array per block instead of one per thread: `Stmt::StorePtr` and `PtrExpr::Element` reach the block's elements, each an access for the race detector exactly as a `Shared` element's is (a write unordered with another thread's access is a `DataRace`; a barrier orders them). The element's space is stated and is neither `Generic` nor `Private`; only the entry function may use one; the interpreter stores a base and an offset, never bytes, and no other statement names the array. `unpopped-cpu-c` declines a kernel with one. Verified by `tests/kernel_ptr_shared_array.rs`.

A called function's struct parameter may have pointer fields: `StructField::pointer(name, elem, (space, role), local)` binds a pointer local, and a call fills the struct with a `CallArg::Group` whose pointer members are set pointer locals; each is checked as a `ParamKind::Pointer` argument is (element, stated space `Global` or `Constant`, and the role against every base it may name). Effects of the callee land on what each field names. Such a struct is held only by a `GroupKind::Struct` group made to be passed (no statement reads or writes it), a function nothing calls may not have one, and it has no launch layout (`ParamsBlock::of_struct` declines). `unpopped-cpu-c` and the reverse-mode transform decline it. Verified by `tests/kernel_ptr_struct.rs`.

A kernel body that opens a namespace the source declares (`using namespace a::b;`) now lifts: the directive changes no lookup the walker does, because a name is found under its one declaration and a name declared in two namespaces declines where it is used. A namespace the source does not declare still declines. Verified by `kernel_body_using_declarations`.

---

## `0.142.4` — test: a GEMM epilogue that keeps the top two of each row (CUTLASS 38)

`tests/kernel_gemm_topk.rs` runs a kernel-layer GEMM whose epilogue keeps the two largest values of each output row with their column indices, ties to the lower column. The reference sorts each row; two mutants (a tie won by the later column, a new best that does not demote the old one) fail by value or index. No new IR.

— lane: unpopped-leaves

---

## `0.142.3` — docs: a design note for lane facts (U50b)

`docs/design-lane-facts.md` weighs a hint field against a checked cross-lane fact statement for `max_contiguous` and `max_constancy`, recommends the checked statement with no result, and says what an emitter may and may not do with it. Nothing is built.

— lane: unpopped-leaves

---

## `0.142.2` — docs: two union-row corrections (Triton 12 and 56 are already expressible)

The 2026-12-13 rescore note now says that `fence_async_shared` is `Stmt::ProxyFence` over `Shared` and that the tensor-map tf32 flag is `TensorMapField::ElemType` data, so neither row needs a new statement. Documentation only.

— lane: unpopped-leaves

---

## `0.142.1` — docs: refresh the 2026-12-13 rescore for rows built since

The rescore note now shows CUTLASS 15, 23, 51 and 55 as built, the `Max` shape expression, the weak compare-exchange, the wgmma `.b1` form and the tensor-memory load wait as built, each with the test that shows it, and the summary counts follow. CUDA 21 and CUDA 24 are left for after their pull requests merge. Documentation only.

— lane: unpopped-leaves

---

## `0.142.0` — **BREAKING**: `Stmt::PrefetchBulk`, the 1-D bulk prefetch into L2 (CUDA 9, Mojo 33)

A new `Stmt` variant `PrefetchBulk { src, elems }`: `cp.async.bulk.prefetch.L2.global`, a hint to bring consecutive elements of a global buffer into L2, with no tensor map (`PrefetchTensor` is the tile form). The checker needs a readable global buffer place and a size that is a multiple of 16 bytes. It changes no value and is never a fault, so the reference interpreter and the serial C emitter run it as nothing; emitters for other manufacturers decline it by name. Verified by a fixture, `tests/kernel_prefetch_bulk.rs` and `unpopped-cpu-c/tests/kernel_prefetch_bulk_ignored.rs`.

— lane: unpopped-leaves

---

## `0.141.0` — **BREAKING**: `Stmt::BulkWait` gains `read` (TK 23)

`Stmt::BulkWait { pending }` becomes `BulkWait { pending, read }` (`read` defaults to false when read from serde). With `read` the wait ends when the older bulk groups have finished reading their `Shared` sources (`cp.async.bulk.wait_group.read`): the sources may be written again, the destinations stay in flight, and a wait without `read` is still owed before the kernel ends. It is a wait only; no bulk copy or store is added. The serial C emitter still declines the bulk statements by name. NVIDIA only. Verified by two tests in `tests/kernel_bulk_store.rs`, each with a control.

— lane: unpopped-leaves

---

## `0.140.0` — **BREAKING**: `Stmt::MbarArriveDrop`, `mbarrier.arrive_drop` (CUDA 21)

A new `Stmt` variant `MbarArriveDrop { bar }`: an arrival that also lowers the arrival count every later phase of the barrier expects. It is the same release-class atomic access with the same traps as `MbarArrive`, and it counts threads only (no transaction bytes, no copy). The oracle models it; the serial C emitter declines it by name, like the other `mbarrier` statements. NVIDIA only. Verified by a fixture and `tests/kernel_mbar_drop.rs`, whose control (the same sequence with a plain arrival) deadlocks.

— lane: unpopped-leaves

---

## `0.139.0` — **BREAKING**: `Stmt::AtomicCasWeak` gains a `failure` order (Mojo 61)

`Stmt::AtomicCasWeak` now carries a second memory order, `failure`: the order of the load when the exchange does not store (a mismatch or a spurious failure), as C++ `compare_exchange_weak` has two. The checker admits `Relaxed`, `Acquire` or `SeqCst` for it; a failed exchange stores nothing, so it cannot release. The reference interpreter applies `order` when it stores and `failure` when it does not, so a failed exchange acquires only if `failure` does (test `the_failure_order_decides_what_a_failed_exchange_acquires`). Code that builds the statement adds `failure`; `Relaxed` keeps the old release-and-acquire-free failure path, but note the old single `order` also acquired on failure. NVIDIA only; the serial C emitter still declines the statement by name.

— lane: unpopped-leaves

---

## `0.138.1` — docs: addendum to the 2026-12-13 re-score for the MMA and tensor-memory rows

Adds `docs/ir-union-evidence/rescore-2026-12-15-mma.md`: which "still missing" entries of the MMA, wgmma and tensor-memory rows changed with the builds since `94af3f1b` (16-lane shapes, load/store waits, `ld.red`, `.spcompress`, wgmma `.b1`), and which stay open or held. No score moves between Open, Partial and Built. No code change.

---

## `0.138.0` — **BREAKING**: `Stmt::PtrCompare`, pointer comparison

A new statement `Stmt::PtrCompare { local, op, lhs, rhs }` (`PtrCompareOp::{Eq, Lt}`) declares a `Bool` local from two pointer locals of one element type: pointers into one memory compare by element offset, `==` of two different memories is false, and `<` of two different memories traps in the interpreter. The checker takes it in the entry function only; `unpopped-cpu-c` declines it by name. Verified by `tests/kernel_ptr_compare.rs` (a mutant turning `<` into `<=` is caught).

`unpopped::lift::binary_fn` maps `pow` as well as `powf` to `BinaryOp::Pow`, so a kernel body calling `pow(double, double)` lifts (it declined before). Verified by `kernel_body_binary_libm_bitcasts::pow_lifts_in_both_spellings_for_float_and_double`.

---

## `0.137.1` — `HardwareCounter::SmCount`, the multiprocessor count (ThunderKittens 44)

A new `HardwareCounter` variant `SmCount`: a `U32` read of the number of streaming multiprocessors (PTX `%nsmid`), the same for every thread. It is a bare number: Unpopped derives no grid, slice or iteration count from it. The checker types it as `U32`; the reference interpreter and the serial C emitter refuse it by name, like the other counters. NVIDIA only. Verified by `tests/kernel_hardware_counters.rs`.

— lane: unpopped-leaves

---

## `0.137.0` — **BREAKING**: `Stmt::Tcgen05Ld::compress`, `tcgen05.ld.spcompress`

Adds `Tcgen05Compress` and the field `compress` to `Stmt::Tcgen05Ld` (every literal of the statement names it): a load that keeps two of every four `f32` values by `max`/`min`, optionally `.abs`, and writes the kept values in column order to `dst` and a 2-bit index per kept value to a `U32` word allocation, with `.red` taking the same operator. Interpreter and checker only, NVIDIA only; no emitter lowers it and the sparse MMA that would consume the result stays held. PTX 9.5 states the selection, NaN and `-0.0` rules and the 4-bit index placement (Figure 43) but not the 2-bit one, and leaves ties implementation-specific; the model narrows the figure's order and keeps the lower column on a tie, both documented as not to be relied on. Ten tests in `tests/kernel_tcgen05_compress.rs` (hand-worked values; five seeded oracle mutants each fail at least one).

---

## `0.136.1` — docs: the MMA atom coverage table and the U7 row at origin/main ba848267

Refreshes `docs/mma-atom-coverage.md` (it still said the 2:4 sparse `m16n8k16` atoms, wgmma mixed types, f16 accumulators, `.b1`, block-scaled tcgen05 and the tcgen05 data movement were not built) and rewrites the stacked ROADMAP U7 row as built, refused, declined, blocked and held. Two findings are recorded: block-scaled K = 256 is not a shape (PTX 9.5 Table 50 lists no dense K = 256 for a block-scaled kind), and `.kind::mxf8f6f4` at K = 64 stays refused because PTX 9.5 (`scale_vec::1X`) and CUTLASS `mma_traits_sm107.hpp` (a 32-element scale block over K = 64) disagree on its scale count. The refusal test now names that conflict. No code change.

---

## `0.136.0` — **BREAKING**: `Stmt::Tcgen05Fence`, `tcgen05.fence::before_thread_sync` and `::after_thread_sync` (CUDA 24, CuTe 53)

A new `Stmt` variant `Tcgen05Fence { after }`: an ordering statement between a thread's asynchronous tcgen05 operations and its thread synchronization. It takes no count and waits for nothing. The checker needs a warp-multiple launch, the oracle treats it as an ordering edge that changes no state and traps nothing, and the serial C emitter declines it by name. NVIDIA only; other emitters decline it. Verified by a fixture and by `tests/kernel_tcgen05_fence.rs`.

— lane: unpopped-leaves

---

## `0.135.0` — **BREAKING**: `Stmt::Tcgen05Ld::red` (`tcgen05.ld.red`), `Wgmma` on `B1` operands (U7)

`Stmt::Tcgen05Ld` gains `red: Option<Tcgen05Reduce>` (`tcgen05.ld.red.{min,max}{.abs}{.NaN}`): each thread also reduces the values it loaded to one, written to element 0 of a `Private` allocation. `.32x32b` and `.16x32bx2` only; `f32` elements take `.abs` and `.NaN`, `i32` and `u32` take neither. The new field is not defaulted in a struct literal, so a literal of `Tcgen05Ld` must add `red: None` (the stored text is unchanged). `.spcompress` is not modelled.

`Stmt::Wgmma` accepts `ab: B1` (`wgmma.mma_async.m64nNk256.s32.b1.b1` with `.and.popc`): `D = D + popcount(A & B)` over 256 bits per row, an `I32` accumulator, `n` a multiple of 8, row-major `Shared` tiles only (no register `A`, `b_ty`, `satfinite` or layout). The `.xor.popc` form is not modelled.

Both are interpreter and checker only, NVIDIA only; no emitter lowers them and every other target refuses them by name. New tests `kernel_tcgen05_red` (7) and `kernel_wgmma_b1` (4); a seeded mutation of each oracle (the `.NaN` branch, `K` for `B1`) turns them red.

---

## `0.134.2` — Added

`docs/amd-lane-permutes.md` writes the AMD cross-lane permutes with the existing `Shuffle`, `Broadcast` and `Select`, checked on the interpreter. No IR change.

---

## `0.134.1` — Added

`unpopped-convert` lifts a deduced template call whose body casts to the deduced parameter (`static_cast<T>`, `reinterpret_cast<T*>`). It declined as a body naming the parameter.

---

## `0.134.0` — **BREAKING**: `Stmt::Tcgen05WaitLd` / `Tcgen05WaitSt` and `.pack::16b` / `.unpack::16b` on `tcgen05.ld` / `.st` (U7)

Union rows of `tcgen05.wait` and pack/unpack, oracle and checker only (serial C refuses; NVIDIA only). Source: PTX ISA 9.5
9.7.18.6.2, 9.7.18.8 and 9.7.18.10.4.1.

- `Stmt::Tcgen05Ld` and `Stmt::Tcgen05St` gain `pack: bool` (left out of stored kernels when false). The register side is then a
  16-bit `Private` allocation of twice the length, one element per column, so no register half is chosen.
- `Stmt::Tcgen05WaitLd` and `Stmt::Tcgen05WaitSt` are this thread's completion of its earlier loads and stores.
- **The oracle now refuses kernels it used to run:** an access of a stored cell before the storing thread's `wait::st`
  (`KernelTrap::TensorStoreUnwaited`), and a write of a loaded cell before the loading thread's `wait::ld`
  (`KernelTrap::WriteToInFlightAsyncRead`). Reading loaded registers needs no wait (a true register dependency).
- Not modelled: the warp rendezvous of `tcgen05.wait`; the upper half of a cell after `.unpack::16b` (PTX does not state it;
  the oracle writes zero).

---

## `0.133.2` — Added

`launch_cases()` has a params-block case (`params_block_i32`): two scalars passed as one struct parameter. A runner of the corpus must bind `KernelArg::Struct`, or decline that case by name.

---

## `0.133.1` — a local array of structs `S a[N]` (`unpopped-convert`)

The C-family walker lifts a local array of structs of scalars and one-dimensional scalar arrays as one private allocation per
field, `a[i].f` being element `i` of it, and binds an `S&` parameter of an inlined helper to `a[i]`. A pointer or reference to
an element elsewhere, a whole-element copy, `__shared__` and nested or pointer fields decline. Verified on the oracle.

---

## `0.133.0` — **BREAKING**: `Stmt::AtomicCasWeak`; `DimExpr::max`

`Stmt::AtomicCasWeak` is a compare-and-exchange that may fail although the value matched (C++
`compare_exchange_weak`). It takes a `Bool` local, `stored`, because the value handed back cannot tell a spurious
failure from a success. The reference interpreter fails each thread's first execution of each such statement that would
have stored, so a kernel that does not retry is caught. `unpopped-cpu-c` declines it (it spells no `Bool` local). A new
`Stmt` variant breaks exhaustive matches, hence **BREAKING**. A separate failure memory order is not modelled.

`DimExpr::max` builds the larger of two extents from the existing nodes (no new node or wire tag), with the same range
as `DimExpr::min`.

Fixed in: 0.42.7 to 0.132.x.

---

## `0.132.1` — `auto` of a vector value (`unpopped-convert`)

The C-family walker lifts `auto v = e;` as a vector local when `e` is a vector local, `make_<type>(...)` or a read of a vector
in memory (`auto c = c_ptr[i];`); member access on it declined before. Verified on the oracle.

---

## `0.132.0` — **BREAKING**: `Stmt::Tcgen05Ld` and `Tcgen05St` take a `shape`, with the four 16-lane `tcgen05` shapes (U7)

`TmemShape` adds `.16x64b`, `.16x128b`, `.16x256b` and `.16x32bx2` to the `.32x32b` that was modelled (PTX ISA 9.5 9.7.18.2.3, Figures 186-190). `TmemShape::cell` gives the lane and column of each thread's registers, and the checker and the interpreter use it. `count` is PTX's `.num`, bounded by the shape (Table 61), and the register side holds `shape.registers() * count` elements. The new field defaults to `.32x32b` and is left out of stored text, so stored kernels parse and print as before; code that builds either variant must name it. Interpreter only; only an NVIDIA emitter lowers these statements. Not modelled: `tcgen05.wait`, `.pack`/`.unpack`, load with reduce or compression, lane bases other than 0 and 16 within a warp's lanes. The order of registers across repetitions of `.16x128b` and `.16x256b` is read by analogy: the figures draw one. Tests: `kernel_tcgen05_shapes`.

---

## `0.131.15` — CUDA vector kernel parameters passed by value (`unpopped-convert`)

The C-family walker lifts a by-value vector kernel parameter (`float2 v`, `cuFloatComplex alpha`, `int4 n`) as one struct
parameter with the fields `x`, `y`, `z`, `w`, copied into lanes the body may write; it declined before. Verified on the oracle.

---

## `0.131.14` — braced scalar values such as `uint8_t{1}` (`unpopped-convert`)

The C-family walker lifts a braced scalar (`uint8_t{1}`, `float{x}`, `T{}`) as the conversion of its element, or zero when the
braces are empty; it declined before. A struct or vector type, or more than one element, still declines. Verified on the oracle.

---

## `0.131.13` — explicit specialisation picked for a deduced template call (`unpopped-convert`)

The C-family walker inlines the explicit specialisation when a function template is called without `<...>` and one exists for
the deduced types; it declined before. Types with two C++ spellings (`long long`/`long`, `signed char`/`char`) and a
specialisation in another namespace still decline. Verified on the oracle.

---

## `0.131.12` — helpers with statements that return vectors (`unpopped-convert`)

The C-family walker inlines a helper that returns a vector and has more than one `return e;`: statements before it, loops,
branches and early returns, with one result local per lane. A pointer-to-vector parameter (`float2* scratch`) binds to a
pointer of the same vector type; another element type or lane count declines by name. Before this, both declined as
"the type `float2`". Verified on the oracle, including a block sum of vectors in shared memory.

---

## `0.131.11` — more vector value forms lift

- `unpopped-convert`: a vector value may be a call to a helper that is one `return`, a cast to the type it already has, or `c ? a : b` of two vectors, where only the arm taken is read (U19).

---

## `0.131.10` — gate script fix

- `tools/gate.sh`: the format check runs `rustfmt` in batches of relative paths, so a long worktree path no longer fails it (Windows command-line limit).

- `unpopped-convert`: a helper called with leading template arguments written and trailing `typename`s left to deduction (`dequantize_block<QK, QR, dequantize_q5_0>(vx, y, k)`) lifts. It still declines when the helper has an explicit specialisation, or names a deduced type inside `<...>` (U19).

- **Fixed in 0.131.9, affects `unpopped-convert` 0.57.0 through 0.131.8:** a scalar store through a pointer expression that writes its index, `*(p + i++)`, `*&p[i++]` or `(p + i++)[k]`, with `=` or `+=`, ran the increment more than once, so the value was stored at the wrong element and the index ended too high. Loads and atomics were not affected. Re-lift any kernel that used these forms (U19).

- `unpopped-convert`: an unnamed kernel parameter (`double* /*unused*/`, `int`) keeps its place in the argument list instead of declining the kernel (U19).

- `unpopped-convert`: `reinterpret_cast<cuFloatComplex*>(p)` and `(cuDoubleComplex*)p`, and casts to any other alias of a vector type, lift like the cast to the vector type itself (U19).

---

## `0.131.9` — fix in store lowering

- `unpopped-convert`: corrected the lowering of some stores written through a pointer expression. `const_cast` pointer targets and loads now lift, as the `static_cast` and `reinterpret_cast` forms do (U19).

---

## `0.131.8` — a GEMM epilogue that writes scale factors (test)

Union row CUTLASS 23: `kernel_gemm_sfd.rs` is a kernel-layer GEMM whose epilogue stores each vector of four outputs as
`Fp8E4M3FN` together with one `E8M0` scale, and checks both against a separate reference; an amax without `abs` and one scale
per row fail by value. No library change. The plan-layer output role is not built.

Union rows CUTLASS 15, CUTLASS 51 and Triton 18, as kernel-layer tests with separate references and mutants that fail by
value: a product with a triangular, symmetric or Hermitian operand of which only the lower triangle is stored
(`kernel_blas3_structured.rs`); a convolution with a per-channel scale, bias and ReLU in the same kernel
(`kernel_conv_fused_epilogue.rs`); and an `F16`/`Bf16` operand times a block-scaled `E4M3FN`/`E5M2` operand
(`kernel_dot_scaled_half.rs`). No library change; the plan-layer forms are not built.

---

## `0.131.7` — tiled GEMM tests

The complex GEMM and the three-device GEMM kernels also run with one block per output tile, with a tile edge that does not
divide the output. A block that reads the first tile's operands gives a wrong product. Tests only.

---

## `0.131.6` — convert: conversion intrinsics to half and bfloat16 (U19)

`__double2half`, `__double2bfloat16` and `__{int,uint,ll,ull}2{half,bfloat16}_{rn,rz,rd,ru}` lift to one cast that rounds once from the source value. Tested with inputs where rounding through `float` first gives a different result.

A member defined outside its class template for one type, such as `template <> uint8_t MaxR<uint8_t>::init()`, was matched to a use of the class only when both wrote the type the same way as the matcher does internally. With `uint8_t`, `int64_t`, `uint32_t` and the like it was not found, and `decltype(F::init())` or the call declined. Both sides now use one spelling. Tested by running the lifted kernel for four spelling pairs; the test fails without the change.

---

## `0.131.5` — feat: a 16-bit element's address rounded down to its word, in C source (U115)

`uintptr_t a = reinterpret_cast<uintptr_t>(p);` followed by `(unsigned int*)(a & ~uintptr_t(3))` and `a & 2` now lifts to
byte offsets of `p`'s buffer, so a 32-bit compare-and-swap over 16-bit elements becomes a `Place::Raw` atomic that the
emitters already lower. It needs the new `LiftContext::with_buffer_alignment`: the caller states that the buffer is passed
at a multiple of 4 bytes, and the launcher must keep it. Without that claim the source is read as before. The integer
may be masked in those two ways only; any other use declines. The helper's first plain read is kept, so the interpreter
reports a race when two threads hit the same word. Verified by running the lifted kernels in the interpreter
(`tests/kernel_body_word_address.rs`).

---

## `0.131.4` — stores through a named cast

`unpopped-convert`: `static_cast`, `reinterpret_cast` and `const_cast` in a store target are not taken for calls with side effects, so `*reinterpret_cast<float4*>(p) = v` lifts (`tests/kernel_body_cast_store_targets.rs`).

---

## `0.131.3` — `decltype(S::f())` as a type

`unpopped-convert`: `decltype(S::f())` of a static member function with no argument is its return type (`tests/kernel_body_decltype_return.rs`).

---

## `0.131.2` — feature facts for the CUDA targets

`unpopped`: `capset::cuda_target_features` gives the features Baracuda declares for `cuda:sm61` to `cuda:sm100a`, as declared capability facts (ROADMAP U111).

---

## `0.131.1` — template types deduced from every element type

`unpopped-convert`: a template's type parameter is deduced from 8-, 16- and 64-bit integers and the half types too (`tests/kernel_body_template_element_types.rs`).

`unpopped-convert`: `memcpy(&x, &y, sizeof(y))` of two scalar locals of one size lifts as a bit reinterpretation (`tests/kernel_body_memcpy_locals.rs`).

---

## `0.131.0` — **BREAKING**: packed values wider than 128 bits

`docs/design-pointer-group.md` proposes the rest of the pointer group (comparison, pointer call parameters and results, a pointer in a by-value struct, pointer arrays in `Shared`, a cluster-shared space). Nothing is built.

`Pack` and `BitcastPacked` of 8 or 16 lanes are admitted at any typed lane (`float32x16`, 512 bits), and the interpreter computes, loads and stores every wide packed value. An emitter whose language has no type of that shape must refuse it by name or write the lanes separately. A bitcast or an atomic still takes at most one 128-bit word. (Mojo 52)

---

## `0.130.2` — two-dimensional struct fields, and row arithmetic declines

`unpopped-convert`: a struct field `T name[N][M]` lifts. Arithmetic on the name of a multi-dimensional array, which C steps by whole rows, now declines; it had stepped by one element (`tests/kernel_body_nd_arrays_stepping.rs`).

---

## `0.130.1` — `using a::b::X;` in a body

`unpopped-convert`: a `using` declaration in a body lifts when the source declares what it names (`tests/kernel_body_using_declarations.rs`).

---

## `0.130.0` — **BREAKING**: `Stmt::LoadLanes` and `Stmt::StoreLanes`, masked and strided lane accesses

The scale lanes of the block-scaled `mma.sync` atoms are checked against the PTX ISA selection figures, a second source, and pinned by a test. (CUDA 62)

A packed local is loaded from, or stored to, elements `stride` apart along the last index, with an optional mask (and, for a load, a fill), all packed locals. A lane the mask leaves out is not touched. `KernelFn::resolve_aggregates` rewrites each into one scalar access per lane, which the interpreter and cpu-c run; no wider access is implied. (Mojo 55)

Every operator is lane-wise on packed values: `Div`, every `Unary` and every `Binary` join `Add`, `Sub`, `Mul`, `Fma`, `Min`, `Max`, `Select` and `Cast`; `Qualified` is still refused. The interpreter and cpu-c run them lane by lane. (Mojo 52)

`ViewDecl::recast`: a view read as another element type of a byte or more, over the same bytes (CuTe 22). `ViewDecl` gains `elem`, skipped when unset.

The interpreter reports a packed value wider than 128 bits as unsupported.

---

## `0.129.7` — half bit casts and two-byte memcpy

`unpopped-convert`: `__ushort_as_half`, `__half_as_ushort` and the `short` and `bfloat16` forms lift, and `memcpy` into a two-byte scalar lifts (`tests/kernel_body_half_bits.rs`).

`unpopped-convert`: a call to a name with both a function template and plain overloads lifts: an exact plain overload first, else the template, whose type is also deduced from an array element (`tests/kernel_body_template_overloads.rs`).

---

## `0.129.6` — `++` and `--` on floating targets

`unpopped-convert`: `++` and `--` step a `float` or `double` local, element or lane. Expected values are MSVC's (`tests/kernel_body_float_increment.rs`).

`unpopped-convert`: `fmaf(a, b, c)` and `fma(a, b, c)` lift to the IR's fused multiply-add. Expected values are MSVC's (`tests/kernel_body_fma_calls.rs`).

`unpopped-convert`: a `for` that is not a counted loop may have an assignment, several names or nothing as its initializer, and may leave out its condition or update; a `do` body may `continue`. Expected values are MSVC's (`tests/kernel_body_general_loops.rs`).

---

## `0.129.5` — documentation

Re-score of the READY and LANE rows of the 2026-12-07 union census: 75 built, 36 partial, 24 open (`docs/ir-union-evidence/rescore-2026-12-13.md`).

---

## `0.129.4` — floating-literal macros lift

`unpopped-convert`: `#define EPS 1e-6f` (also signed or parenthesised) is replaced where it is used, as the C preprocessor does. Expected values are MSVC's (`tests/kernel_body_float_macros.rs`).

---

## `0.129.3` — added

`layout_algebra::BasisLayout`: strides that are basis elements, so an index maps to a coordinate; the identity layout, scaling, slicing and composition. (CuTe 13 and 44)

`TensorMapField::FillMode` now says what zero fill does at a tile load and that the interpreter does not run it. (ThunderKittens 25)

`Layout::column_major_interleaved`, `row_major_interleaved` and `channel_blocked`, the named interleaved layouts. (CUDA 56)

`unpopped::packed6`: the packed 6-bit buffer layout (four elements in three bytes): host `pack` and `unpack`, and kernel expressions that take codes out of a three-byte group and build one. (CUDA 61)

Shape operations on a tile value: `Layout::reshape`, and `ViewDecl::slice`, `reshape`, `view` and `index_of`. (Triton 2, Mojo 38 and 39)

---

## `0.129.2` — arrays sized by their initialiser; `sizeof` in loop bounds

`unpopped-convert`: a one-dimensional `T a[] = {..}` lifts, in a function or at file scope, and a loop bound may use `sizeof`, as in `sizeof(a) / sizeof(a[0])`. Expected values are MSVC's (`tests/kernel_body_unsized_arrays.rs`).

---

## `0.129.1` — constant arrays at file scope lift

`unpopped-convert`: a `const` or `constexpr` array at file or namespace scope, with an initialiser list and an explicit size, is readable in the kernel and in its functions. Expected values are MSVC's (`tests/kernel_body_global_arrays.rs`).

---

## `0.129.0` — Breaking: `CollectiveKind::Sort`, a block or subgroup comparison sort (CUDA 35)

- A new `CollectiveKind::Sort { order }`: the thread of rank `i` receives the `i`-th value, stably, NaN greatest. The interpreter runs it; cpu_c declines it by name. Exhaustive matches on `CollectiveKind` need the arm.

- `TiledCopy::exact` refuses a thread-value layout that leaves an element of the tile out or holds one twice, so a loop over each thread's partition through views needs no bounds guard.

- A `ViewDecl` names a sub-tile of an allocation by a static layout and a run-time origin, and `Place::View` is an element of it in a `Load` or a `Store`. It is rewritten into the allocation element before a kernel is checked, run or lowered.

---

## `0.128.4` — names are looked up by namespace, or decline

`unpopped-convert`: a file-scope constant is looked up from the namespace that uses it, and `ns::N` and `::N` read it. A kernel that reaches a function, struct, enum, alias or template that two namespaces declare now declines, where it could take the other namespace's declaration.

---

## `0.128.3` — A contraction with transposed operand roles evaluates and lifts (CUDA 55)

- The plan evaluator and `lift_contraction_opdef` read each operand of a contraction by its `ContractionAxes` roles, so `[K,M]`, `[N,K]` and other role orders give the right product. Before, the plan evaluator assumed `[M,K]` by `[K,N]` positions and the lift declined any other order. No key changes.

- `tests/kernel_lcsf_ring.rs` runs a persistent task loop whose results pass through a two-stage shared ring with a finalize step, on several block counts, with a control that removes a barrier. Test only.

- `AllocDecl::struct_of_arrays(name, members)` names each member `name.member`; each keeps its own element type, length and alignment. The members are ordinary allocations.

---

## `0.128.2` — hex literals and bit operators in macros

`unpopped-convert`: a macro body may be a hex literal, and macro bodies and `#if` take `<<`, `>>`, `&`, `^`, `|` and `~`. A literal or left shift that C does not type as `int` (or `long`) still declines at its use, now including a large octal literal.

---

## `0.128.1` — preprocessor comparisons and dependent macros follow C

`unpopped-convert`: in `#if`, `==`/`!=` bind looser than `<`/`>`; a condition that mixes a `u` literal with a value below zero declines; and a macro computed from a macro that is later redefined or undefined no longer keeps its old value (it declines at a use).

---

## `0.128.0` — **BREAKING**: `IntOp3::Bfe`, `Bfi` and `MadHi`, bit fields and the high product (CuTe 61)

- `IntOp3::Bfe { signed }` is `bfe`, `IntOp3::Bfi` is `bfi.b32` with the start and length packed in `c`, and `IntOp3::MadHi { signed }` is `mad.hi` (`mul.hi` with `c = 0`), all on 32-bit words. The interpreter runs them; cpu_c declines them by name.

- `DimExpr::ceil_div`, `DimExpr::floor_mod` and `DimExpr::min` build those operations from the existing `Sub`, `Mul` and `Div` nodes; no node, wire tag or key is added. A zero divisor and `i64::MIN / -1` decline as `Div` does.

- `ScalarExpr::fold_lanes(vector, lanes, combine)` folds `Extract(vector, i)` left to right, for a vector sum, maximum and the like. It builds existing nodes only.

- New `Stmt::LaneShuffle { values, lanes, results }`: `results[i]` receives `values[lanes[i]]`, so shuffle, interleave and rotate are constant index lists. The interpreter runs it; cpu_c declines it by name. Exhaustive matches on `Stmt` need the arm.

- `KernelFn::no_inline` (`with_no_inline`) records that a function asks not to be inlined. It changes no result, and a target may ignore it.

- A `Collective` of `Shuffle` or `Broadcast` may name `Scope::Warpgroup` in a launch of whole warpgroups; lanes are numbered over the 128 threads. The interpreter runs it; cpu_c declines it by name.

---

## `0.127.2` — `defined` and `#ifdef` see every macro

`unpopped-convert`: `defined(M)`, `#ifdef M` and `#ifndef M` now count a macro whatever its body (function-like, or not an integer), as C does. An `#if` that needs the value of such a macro declines.

---

## `0.127.1` — a struct field binds to a reference; nested brace lists

`unpopped-convert`: a scalar struct field may be a reference argument or initialise a reference, and a brace list may hold a nested struct's own brace list. Expected values are MSVC's (`tests/kernel_body_struct_values.rs`).

---

## `0.127.0` — **BREAKING**: `IntOp3::Dp4a` and `IntOp3::Dpx` (CUDA 88)

- `AtomicOp::AddFtz` is `atom.add.f32` without `.noftz`: subnormal inputs and results are same-signed zeros, on an `F32` buffer element. The interpreter runs it; cpu_c declines it by name.

- `IntOp3::Dp4a` is `dp4a`, a four-byte dot product with accumulate. `IntOp3::Dpx(DpxOp, DpxType)` is the integer three-operand maximum and minimum of CUDA's DPX intrinsics, with the `relu` and two-halves forms. The interpreter runs them; cpu_c declines them by name.

- `KernelFn::fast_math` (`with_fast_math`) reads a function's qualifiable `f32` operations as `ftz`, and `approx` where the operation takes it; a node with its own `Qualified` keeps it. The interpreter runs it; cpu_c declines it by name.

- `View::Nested` reads each iteration axis through a list of `(extent, stride)` modes, fastest first. `view_layout::layout_to_nested_view` makes one (or a `View::Layout`) from a layout and the iteration extents. The interpreter and `view_to_layout` read it; a lift declines it. `View::declared_extents` gives the extents a view carries.

- `KernelFn::restrict_params` (`with_restrict`) declares that a buffer parameter's storage is reached through that parameter only. The interpreter refuses a launch whose pointer array names a listed parameter (`KernelTrap::RestrictAliased`); it does not check accesses. New reasons `KernelError::BadRestrict` and `KernelTrap::RestrictAliased`.

- `Stmt::TileAxpby` adds a scaled tile to a scaled tile, at `f32`, `f64`, `f16` or `bf16`, both tiles read at every element. The interpreter runs it; cpu_c declines it with the other tile statements. A tile fill is `Stmt::TileFill`, already present.

---

## `0.126.3` — struct brace lists take array fields and leave fields out; `p++` moves a pointer

`unpopped-convert`: a struct brace list may give an array field its own list and may leave trailing fields out (zero, as in C), and `++`/`--` moves a pointer local as a statement. Passing a struct field to a reference parameter still declines. Expected values are MSVC's (`tests/kernel_body_struct_values.rs`).

---

## `0.126.2` — a `switch` that falls through lifts

`unpopped-convert`: a `switch` whose groups fall through into later ones, or whose `default` is not last, lifts. A fall-through past an unbraced declaration still declines. Expected values are MSVC's (`tests/kernel_body_c_conversions.rs`).

---

## `0.126.1` — a shift evaluates its left operand first

`unpopped-convert`: in `i << i++` and `i >> (i = 1)` the left operand is now read before the right one writes it, as C++17 does (`tests/kernel_body_assignment_order.rs`).

---

## `0.126.0` — **BREAKING**: complex element lanes in kernels; unsupported complex nodes are refused (ThunderKittens 8)

- In a kernel body `BitcastPacked(z, F32, 2)` reads a `Complex64` as its `(re, im)` lanes (`F64` for `Complex128`), and `Bitcast` of a two-lane `Pack` builds one, so real part, imaginary part, conjugate and negation can be written.
- `check_kernel` now refuses a `Unary`, `Binary`, `Fma` or `Qualified` node with a complex operand, and a `Select` with a complex condition, with the new `TypeError::ComplexOperation`. The interpreter has no result for any of them.

- `ScalarExpr::IntOp3(IntOp3, a, b, c)` is a three-operand operation on 32-bit integers: `Lop3(lut)`, `Prmt(PrmtMode)`, `FunnelShift { left, clamp }` and `PackSat { signed, bits }`, each as PTX ISA 9.5 defines it. Kernel bodies only.
- The interpreter runs it. Every emitter here declines it by name; `DeclinedOp::IntOp3` is the new reason.

- `CollectiveKind::TransposeM8N8` transposes an 8 by 8 matrix of 16-bit elements held across a 32-lane warp, each lane's two elements packed in a `U32` (PTX `movmatrix.sync.aligned.m8n8.trans.b16`). The interpreter runs it; cpu_c declines it by name. The layouts follow the PTX ISA's two fragment figures.

---

## `0.125.2` — an assignment evaluates its right side first

`unpopped-convert`: an assignment to a buffer or array element whose sides write something (`a[i++] = i`) now evaluates the right side before the target, as C++17 does (`tests/kernel_body_assignment_order.rs`, expected values from MSVC). A member of such a target declines.

`unpopped-convert`: a `return` inside a constant `for` of a called function failed `check_kernel`, because the loop was unrolled. Such a loop now lifts as a loop (`tests/kernel_body_constant_loop_exits.rs`).

---

## `0.125.1` — a parenthesised assignment or increment lifts as a statement

`unpopped-convert`: `(x = 5);` and `(x++);` lift as statements (`tests/kernel_body_assign_comma_values.rs`).

`unpopped-convert` fix: a constant `for` whose body held a `break` or `continue` was unrolled into the loop around it, so those statements left or restarted the outer loop (wrong results, no error), and with no outer loop the kernel failed `check_kernel`. Such a loop now lifts as a loop (`tests/kernel_body_constant_loop_exits.rs`).

---

## `0.125.0` — **BREAKING**: `Stmt::ClusterProxyFence`, one-directional proxy fences at cluster scope (CuTe 53)

- `Stmt::ClusterProxyFence { acquire }` is the `fence.proxy.async::generic` release, or acquire, at cluster scope. It needs a launch with cluster dimensions.
- NVIDIA emitters only: the interpreter and `unpopped-cpu-c` refuse it by name.

- `Stmt::Tcgen05St { dst, col, count, src }` is `tcgen05.st.32x32b`: each thread writes `count` columns of its tensor-memory lane from its `Private` allocation, the reverse of `Tcgen05Ld`.
- The interpreter runs it; `unpopped-cpu-c` declines it. No emitter here lowers it.

---

## `0.124.4` — local references lift

`unpopped-convert`: `T& r = x;`, `auto& e = a[i];` and `const T& c = v;` lift. Verified on the launch oracle (`tests/kernel_body_local_references.rs`).

`unpopped-convert`: a function template called without `<...>` deduces its type from a `T` or `T&` argument that is a name or a literal of type `int`, `unsigned`, `float` or `double`. Anything computed, `bool` or narrower still declines. Verified on the launch oracle (`tests/kernel_body_scalar_deduction.rs`).

`unpopped-convert`: a source function written `auto f(...) -> T` with a scalar or `void` `T` lifts. Verified on the launch oracle (`tests/kernel_body_trailing_return.rs`).

---

## `0.124.3` — a fallback cluster shape and a dependent-launch opt-in on `LaunchShape`

`LaunchShape::fallback_cluster` and `LaunchShape::dependent_launch` (union row CuTe 62), with the builders
`with_fallback_cluster` and `with_dependent_launch`. The checker holds a fallback shape to the cluster it stands in for
and to the grid. NVIDIA launch settings: the interpreter runs the preferred cluster and does not read the opt-in, and
`unpopped-cpu-c` declines both by name.

---

## `0.124.2` — assignment and the comma operator lift as values

`unpopped-convert`: assignment to a named scalar as a value (`while ((x = a[i++]) != 0)`) and the comma operator (`i++, j--`, also as a `for` update) lift. Verified on the launch oracle (`tests/kernel_body_assign_comma_values.rs`).

`unpopped-convert`: the C-family walker lifts `++` and `--` on a buffer or array element, `*p`, a struct member, a vector lane and a scalar whose address is taken, as a statement and as a value. Verified on the launch oracle (`tests/kernel_body_element_increment.rs`).

`unpopped-convert` fix: a `for` whose bound or step the body changed through a lambda, a struct method or a namespaced function lifted as a `For`, which reads the bound once, and so ran more passes than C. The lowered body is now checked and such a loop declines (`tests/kernel_body_loop_hidden_writes.rs`).

---

## `0.124.1` — narrow increments, narrow loop counters and `sizeof` of a value lift

`unpopped-convert`: the C-family walker lifts `++`/`--` on integers narrower than `int`, `for` loops with a narrow counter, and `sizeof` of a local, an array, an array element or a pointed-to element. These declined before. Verified on the launch oracle (`tests/kernel_body_narrow_increment_sizeof.rs`).

---

## `0.124.0` — **BREAKING**: `Stmt::MbarInval`, invalidating an `mbarrier`

`Stmt::MbarInval` (union row Triton 57, `mbarrier.inval`) invalidates the barrier at a place, so its element can be used
again or re-initialised. The launch interpreter traps a later use, and an invalidation of a barrier that is not
initialised, as `KernelTrap::MbarrierMisuse`. NVIDIA only: `unpopped-cpu-c` refuses it by name. A new `Stmt` variant,
so every exhaustive match must handle it; `fixtures` has one.

---

## `0.123.1` — fix: unary `+` promotes a narrow integer in the source walker

`unpopped-convert`: `+a` of a `char`-sized or `short`-sized integer is an `int`, as in C, so `auto b = +a;` no longer keeps the
narrow type. Test: `kernel_body_auto_locals.rs`.

---

## `0.123.0` — **BREAKING**: `ElementKind::{I2, U2}`, the KISS `i2` and `u2` tokens (union row CUTLASS 81)

`ElementKind` gains two variants, with the `S2`/`U2` storage newtypes (KISS-CLASSIFY-6.1-0023: four per byte, element 0 in
the two low bits). They are lowered where `i4`/`u4` are: a `Load` from a sub-byte buffer, a wrapping `Cast` to or from an
integer, packed lanes, the interpreter and the serial C emitter. No matrix or tile operation takes them. The vendored KISS
dtype manifest and structure-key vectors are re-copied at KISS 870eb2b2. Checked: the emitted C agrees with the interpreter
over every 2-bit field value.

---

## `0.122.5` — fix: `auto` deduces `bool` in the source walker

`unpopped-convert`: `auto x = e;` whose initialiser has the C type `bool` (a literal, comparison, `&&`, `||`, `!`, a cast to
`bool`, or a read of a `bool` name, element, field or call result) is now a `bool`, so later stores into it are `!= 0`; so is
a scalar `bool` parameter. Template-deduced arguments, `auto` return types, `decltype` and references still decline. Tests:
`kernel_body_bool_conversions.rs`, `kernel_body_struct_layouts.rs`.

---

## `0.122.4` — a pure extern call in an address or a mask

`ScalarExpr::ExternPure` (ROADMAP U11) is now hoisted from the addresses, masks, fills and atomic operands of the
memory statements too, not only from values, conditions and `For` bounds, and the effects analysis looks in the same
places. Triton's `pack` needs no field: an asm instance over `N` elements is a declaration with `N` times the
parameters and results.

---

## `0.122.3` — conversions to `bool` follow C on further routes

- `unpopped-convert`: conversions to `bool` in stores through a `bool*` and in `bool` template arguments follow C.

- `unpopped-convert`: template argument types and explicit specialisation selection follow C++; an argument the walker
  cannot evaluate beside a specialisation declines.

---

## `0.122.2` — a tensor-memory cell as a memory operand of `Stmt::ExternCall`

A `Place::Alloc` of a `MemorySpace::Tensor` allocation can now be a memory operand of an extern call (ROADMAP U105,
union row Triton 65): the cell is `lane * columns + column`, the kernel must be launched, the allocation must have the
shape the `tcgen05` statements take, and the declaration must list `Tensor` in the effect it uses. Ordinary loads and
stores still refuse tensor memory. The interpreter and `unpopped-cpu-c` refuse the call by name, as they refuse every
call with memory operands, so only a target body runs it.

---

## `0.122.1` — docs: review records are no longer kept in this repository

The two review record files are removed, and comments, error text, the roadmap, the changelog and design notes now say what
is refused and on which hardware without the record detail. No behaviour change; the text of one `unpopped-cpu-c` refusal
and of one conformance assertion changed.

---

## `0.122.0` — **BREAKING**: `Stmt::TileShape`, shape operations on opaque tiles

`Stmt::TileShape { d, op }` writes a tile from other tiles or from a sequence: `TileShapeOp::Slice`, `Concat`,
`Interleave`, `Flip`, `Reshape`, `Gather` (elements picked along an axis by an `I32` tile of positions) and `Arange`
(`I32`, wrapping). Shapes are static, the statement is reached in uniform
control, and it names no lane layout. The checker and the CPU oracle implement it; `unpopped-cpu-c` refuses it by name
with the other tile statements, and no emitter lowers it. `Stmt` is exhaustive, so a consumer that matches it needs a new
arm. Tests in `crates/unpopped/tests/kernel_tile_shape.rs`. Union rows Triton 2 and Triton 13.

---

## `0.121.2` — `view_layout::reshape_to_layout`, address math for a rank-changing reshape (union row CuTe 14)

`reshape_to_layout(producer_shape, producer_strides, iter_shape)` gives the layout of a reshape of any rank change over a
producer that need not be contiguous, or declines when no layout says it. `view_to_layout` is unchanged: a
`View::Reshape` carries no producer shape and a rank change there is still refused. Checked by reading every accepted
reshape of 24 elements, over five padded, transposed and broadcast producers, against the row-major producer offsets.

`unpopped_vocab::layout_algebra::{TiledMma, TiledCopy}`: an MMA atom or thread grid, and a tile copy, as thread-value layouts,
with `partition_A`/`B`/`C` and `partition_S`/`D` as methods and `TiledMma::repeat` for a thread grid of atoms. Vocabulary
only: no new statement, no IR or emitter change. Checked against hand-written element formulas, and the CuTe 26 and 31 recipe
kernels also run over partitions taken from the object.

---

## `0.121.1` — `unpopped-convert` lifts C pointer arrays and 64-bit pointer/integer conversions

C source with a local array of pointers (`T* a[N];`, `a[i] = p;`, a pointer read back from `a[i]`) and with conversions through a 64-bit integer (`(uintptr_t)p`, `(T*)x`) now lifts to the pointer arrays and conversions of 0.119.0; `uintptr_t` is read as `uint64_t`. Such pointers are in the `Generic` space, so only an emitter that takes `Generic` pointers lowers them. Verified by running the lifted kernels in the interpreter (`tests/kernel_body_pointer_values.rs`). ROADMAP U104.

---

## `0.121.0` — **BREAKING**: `Stmt::MatVec` and `Stmt::OuterAccumulate` take half, FP8 and 8-bit integer factors

`matrix` and `input` (`row` and `col` for `OuterAccumulate`) may each be `F32`, `F16`, `Bf16`, `Fp8E4M3FN` or `Fp8E5M2`,
with the sums in `F32`, or each `I8` or `U8`, with the sums in `I32` (exact, then wrapped). Before, all operands were
`F32`. The statements and their fields are unchanged, so nothing stops compiling, but **an emitter that lowers either
statement must now read the element of each place and decline a combination it cannot spell**; one that assumes `F32`
would emit a wrong program. `unpopped-cpu-c` still refuses both statements by name. No emitter lowering is added.
Checker and oracle tests in `crates/unpopped/tests/kernel_matvec.rs`. Union row Slang 27.

An `AtomicRmw` `Max` or `Min` on an `F16`, `Bf16`, `F32` or `F64` element used to be refused by the checker. It now
checks and runs, with the rule of `BinaryOp::Max`/`Min` on (old, operand): a NaN wins (the old one if both are), and the
old value is kept on a tie, `-0.0` against `+0.0` included. **An emitter that spells `AtomicOp::Max`/`Min` from the op
alone must now look at the element**: a `maxNum`-style native atomic drops a NaN and is not this statement, so write a
compare-and-swap loop or decline. `unpopped-cpu-c` refuses the float forms by name, the CUDA converter declines
`atomicMax`/`atomicMin` on floating-point elements, and the scatter lift still declines a float atomic max or min.
Tests in `crates/unpopped/tests/kernel_atomic_rmw.rs`. Union row Slang 30.

---

## `0.120.1` — tools, `tools/gate-locked.sh` runs two gates at once, never two in one worktree

The local gate lock has two slots (`C:/cb/gate.lock` and `C:/cb/gate.lock.2`; `GATE_SLOTS`, default 2), so a second worktree no longer waits behind a gate of about an hour. Two gates never run in one worktree, the queue order is unchanged, and `--status` prints every holder. Slot 1 keeps the old path, so worktrees with an older copy of the script still take part, in slot 1 only. To make that safe, `cpu_end_to_end.rs` now writes its generated C and programs under the build's `CARGO_TARGET_TMPDIR` instead of the shared `%TEMP%/unpopped-e2e`, where two runs could overwrite each other's files. `GATE_SLOTS=1` restores one gate at a time. Verified by `tools/test-gate.sh`, including a mutant without the same-worktree test. CI requirements are unchanged; no crate source changed.

---

## `0.120.0` — **BREAKING**: block-scaled `tcgen05.mma` at `K = 96` and `K = 128`, and the 128-lane scale A layout (U7)

`Tcgen05BlockScale` gains `k` (32 for `.kind::mxf8f6f4`; 64, 96 or 128 for `.kind::mxf4` and `.kind::mxf4nvf4`) and
`sfa_128_lane` (the `sm_107f` layout in which row `r` of the scale of `A` is held by lane `r` of one column). Code that
builds the struct must set both: `k: 32` or `k: 64` and `sfa_128_lane: false` keep the previous meaning. `vec` is now
`K / 32` (`.block32`) or `K / 16` (`.block16`, `mxf4nvf4`), so 3, 6 and 8 are admitted, and a row whose scale bytes pass
the end of a tensor-memory word continues one column group on. Checker and interpreter only; `unpopped-cpu-c` still
refuses block scaling. Layouts were read from the figures of PTX ISA 9.5 section 9.7.18.10.7 and checked against a
reference written separately from the interpreter, `tests/kernel_tcgen05_block_scaled.rs`. Still refused: `m` other than
128 (PTX's shape table gives the block-scaled kinds `M = 128`) and `mxf8f6f4` at `K = 64`.

The scale of `.kind::mxf4nvf4` may also be `F8UE5M3` (`.ue5m3`, `sm_107f`). The `mma.sync` block-scaled atoms still
refuse it: PTX gives `mma.sync` no `.ue5m3` form.

---

## `0.119.1` — a pure extern call used as a value in a loop condition or a `for` bound (U11)

`ScalarExpr::ExternPure` is now accepted in a `While` condition and in the `start`, `end` and `step` of a `For`; the
checker refused it there before. A `For` bound is evaluated once, so its call is made just before the loop. A `While`
condition is evaluated on every pass, so its calls move to the top of the body, followed by
`if cond {} else { break; }`, and the loop's condition becomes true; a `continue` comes back to them. A barrier in such
a loop is still refused when the condition may differ between threads. `effects` lists the declarations these calls
name. An index or a mask still cannot hold one. Checked against the oracle and by a compiled `unpopped-cpu-c`
differential.

---

## `0.119.0` — **BREAKING**: `Stmt::StorePtr` and `Stmt::PtrToInt`: pointer arrays and pointer/integer conversion

Pointers built inside a kernel (ROADMAP U104, `docs/design-u9c-place-ptr.md` section 13).

- `LocalDecl::pointer_array(elem, space, len)`: a per-thread array of pointers. `Stmt::StorePtr` writes an element and `PtrExpr::Element` reads one.
- `Stmt::PtrToInt` declares a `U64` address; `PtrExpr::FromInt` converts an integer back, in the space the destination declares. Both are for the entry function only.
- The checker, the interpreter and `unpopped-cpu-c` run them. An unstored element, an index out of the array, an integer that names no memory the thread can reach, an address that splits an element and an access the memory behind it does not allow all trap.
- `Stmt` is matched exhaustively, so an emitter that does not lower them must decline them by name.
- Not included: a pointer array in `Shared` memory, and the source walker.

---

## `0.118.0` — **BREAKING**: `ElementKind::F8UE5M3`, the unsigned FP8 E5M3 scale type (U47)

`unpopped_vocab::ElementKind` gains `F8UE5M3` (token `f8ue5m3`, KISS-CLASSIFY 6.1-0022), appended last, so no earlier ordinal and no key byte moves and `sk8` stays. The enum is exhaustive, so a downstream `match` needs the new arm. Exponent 5, mantissa 3, bias 15, no sign bit, no infinity, the single NaN `0xFF`, largest finite 114688 (NVIDIA/cutlass `float8.h`; the bias has that one source). It is a stored element like `F8UE4M3`: held, read and written through a `Cast` (which must be `ClampFinite` into it: NaN to `0xFF`, at or below zero to 0, overflow to `0xFE`; the IR's rule, not checked against a vendor conversion), declined as a compute type and at operand 0 of a `structure_key`. Not built: it is no scale of `Tcgen05Mma`'s `block_scale` or of the block-scaled MMA atoms, and no emitter here lowers it (`unpopped-cpu-c` declines it by name). The vendored KISS manifest and key vectors move to KISS `6eb6cc6` (0.35.0 proposed). The dev-dependencies `kiss-ref-core`, `kiss-ops-vocab` and `kiss-classify-vocab` move from 0.4.0 to 0.7.1; none of the released ones carries this token yet.

---

## `0.117.1` — reverse mode of early exits and of `Shared` and `Global` allocations

`unpopped-autodiff` reverse mode covers `Break`, `Continue`, `Return`, in the entry and in called functions, and `Trap`,
by rewriting the exits as integer flags before the two sweeps. It also covers float `Shared` and `Global` allocations,
each with an adjoint allocation in the same memory. Barriers and atomics are still refused. Checked against forward mode.
A `Bool` local declared in a branch or a loop is now refused by name, where reverse mode reported an invalid kernel.

---

## `0.117.0` — **BREAKING**: an optional L2 eviction priority on the tensor-map copy, prefetch and store (`L2Eviction`)

ROADMAP U101. `Stmt::CopyTensor`, `Stmt::PrefetchTensor` and `Stmt::CopyTensorStore` gain the field
`l2: Option<L2Eviction>` (`Normal`, `Unchanged`, `First`, `Last`). It is a performance hint and changes no value;
`None`, the default for serialized statements that lack it, asks for nothing. An NVIDIA emitter builds it with
`createpolicy.fractional` at fraction 1.0 and passes it as the `cache_policy` operand. The interpreter and
`unpopped-cpu-c` refuse all three statements by name, as before. No emitter here lowers it.

Breaking: a struct literal or an exhaustive field pattern over any of the three variants must name `l2`.

Not modelled: the range-based policy, a fraction below 1.0, a chosen secondary priority and the policy converted from
a CUDA access property.

Verified: the checker admits every priority on each of the three statements; a priority survives serialization and a
statement without the field still loads.

---

## `0.116.15` — reverse mode of `While`

`unpopped_autodiff::reverse_bounded` and `reverse_module_bounded` differentiate kernels with `While` in reverse mode.
The caller states the most passes one entry of a `While` may make; the produced kernel traps before the next one.
`reverse` and `reverse_module` still refuse `While`. Checked against forward mode.

---

## `0.116.14` — docs: affected versions of two fixes released in 0.88.0

Affected versions of two things fixed in 0.88.0. The first published release with the fixes is 0.90.2.

- `unpopped`, `contract::ulp_bound` and `ulp_bound_measured_for`: a finite bound was reported for an approximate cosine (`Qualified(Cos)` with `approx` set), where it is now reported as unknown. Do not rely on that figure. Affected: 0.68.0 to 0.87.0.
- `unpopped-convert`: a `cp.async` byte count or `cp.async.wait_group` count written with a leading 0 (octal in C) was read as decimal; it now declines by name. Affected: 0.56.12 to 0.87.0.

---

## `0.116.13` — custom derivatives of functions with buffer parameters

`unpopped_autodiff::CustomDerivative` now accepts a function with buffer parameters. Its derivatives take the buffers as
they are, then a tangent buffer (forward) or a read-write adjoint buffer (reverse) for each floating-point one. Forward
mode refuses a float buffer that is not differentiated. Reverse mode passes only the entry's `Read` and `Write` buffers,
so the derivative reads the values the call saw, and accepts atomic updates in the derivative. Checked against the
generated derivatives.

---

## `0.116.12` — reverse mode of callee allocations with initial values

`unpopped_autodiff::reverse_module` and `reverse_module_with` accept a callee's `Private` allocation with initial values:
the inlined copy has them stored into it at the start of every call, so a call in a loop starts from the table again. A
callee allocation sized by a parameter is still refused. Checked against central differences.

---

## `0.116.11` — 128-bit atomic `Add`, `Max`, `Min`, `And`, `Or` and `Xor` in the checker and interpreter (ROADMAP U64)

An `AtomicRmw` on an `I128` or `U128` element now takes `Add` (wrapping), `Max`, `Min` (signed for `I128`, unsigned for `U128`), `And`, `Or` and `Xor` as well as `Exchange` and `AtomicCas`; `Inc` and `Dec` stay `U32` only and the 256-bit types take no atomic. CUDA documents 128-bit `atomicExch` and `atomicCAS` only, so an emitter lowers the others as a compare-and-swap loop or declines them by name. Verified by `tests/kernel_atomic_128.rs` (every operation on values that differ above bit 64, signed against unsigned order, the carry across bit 64) and two seeded mutants (an unsigned comparison for `I128`, a 64-bit add), each caught.

---

## `0.116.10` — additive: reverse mode through allocations passed to a call (U54)

`unpopped_autodiff::reverse_module` now takes calls that pass an allocation to a buffer parameter, as forward mode does.
Checked against central differences through the oracle, with an array of the entry and one of a callee.

---

## `0.116.9` — additive: reverse mode of callees with `Private` allocations (U54)

`unpopped_autodiff::reverse_module` now takes callees that read and write `Private` allocations of a fixed size without
initial values; each inlined call gets its own copy. Other callee allocations are still refused by name. Checked against
central differences through the oracle, for a call in a loop and with a custom reverse derivative.

A function given an `unpopped_autodiff::CustomDerivative` may now take struct parameters. A struct counts as its fields, in
order: the derivatives take scalar parameters only. Both modes are checked through the oracle against the derivative of
the body.

---

## `0.116.8` — additive: reverse mode of a kernel with `Private` allocations (U54)

`unpopped_autodiff::reverse` and `reverse_module` now take a kernel that reads and writes `Private` allocations and reads
`Constant` ones. Each float `Private` allocation of a fixed size and no layout gets an adjoint allocation that starts as
zeros; a load adds into it, and a store takes the element's value and clears it. Float `Shared` and `Global` allocations,
and callees with allocations, are still refused by name. Checked against forward mode as its transpose, through the
oracle.

---

## `0.116.7` — `KernelFn::program_model` and `ProgramModel::ThreadSpmd`, a kernel states its program model (ROADMAP U65 option A)

A kernel can now state the program model it is written in. `ProgramModel` is `non_exhaustive` with one value, `ThreadSpmd`, the thread layer every kernel is already written in; it is the default and is not serialized, so no kernel changes its text or its revision hash. `KernelFn::with_program_model` sets it. Nothing lowers from another model: the `BlockSpmd` value and its lowering are option B of `docs/options-u65-block-spmd.md` and wait for a read. Verified by `tests/kernel_program_model.rs` (default, omitted from text, round trip, a text that states it).

---

## `0.116.6` — a reduction loop seeded with element 0 lifts again (`unpopped-convert`)

`acc = inK[0]; for (i = 1; i < n; ++i) acc = fmaxf(acc, inK[i]);` (and the `fminf`, `+=` forms) lifts as the reduction over every element again. It declined since the recognisers began to require an ascending loop to start at 0 (0.83.0). It is read that way only when the per-element body is exactly `inK[i]`, the seed is a statement just before the loop in the same block, and nothing else writes the accumulator or takes its address; every other loop from 1 still declines. Verified by two tests in `tests/reduce_scan_loop_steps.rs`.

---

## `0.116.5` — internal: a long checker function split in two, no behaviour change

The operand-layout rules for `Stmt::MmaRawDescriptor` moved out of `check_raw_descriptor` into their own function.
The refusals and their messages are unchanged; the `kernel_mma_raw_descriptor` tests pass as before.

---

## `0.116.4` — `MmaAtom` constructors for the 2:4 sparse `m16n8k16` atoms

`MmaAtom::nvidia_m16n8k16_sparse_f16_f32` and `nvidia_m16n8k16_sparse_bf16_f32` build the PTX
`mma.sp::ordered_metadata` atoms (ROADMAP U109), so a consumer no longer spells their fragment layouts itself. The
layouts are the ones Baracuda's device test compares with the dense product on a GPU; a test here checks each lane's
elements against the written rule. Only an NVIDIA emitter lowers them: the interpreter and `unpopped-cpu-c` refuse them
by name.

---

## `0.116.3` — vector `Load`/`Store` at a byte offset or through a pointer; byte-offset access of an allocation-bound parameter (ROADMAP U15)

A `Load` into a packed local and a `Store` of a packed value now also take `Place::Raw`, `Place::AllocRaw` and
`Place::Ptr` (`*(float4*)(p + off)` in CUDA). It is one access: the byte position is a multiple of the whole vector's size
(`UnalignedVectorAccess`), and the whole vector is in range before any lane is written. `check_kernel` accepts more;
no type changed. A two-lane atomic still names an element (`Logical` or `Alloc`). `unpopped-cpu-c` declines the new forms
by name; another emitter that meets them must spell them or decline.

In the interpreter, a `Place::Raw` access and a vector access of a callee's buffer parameter bound to an allocation
(`CallArg::Alloc`) read and write that allocation. Any other access that has no allocation form (an atomic at a `Raw`
place, a `CopyAsync` from one) is a typed `Unsupported` trap. Verified:
`tests/kernel_vector_access.rs`, `tests/kernel_module_alloc.rs` and `unpopped-cpu-c`'s `kernel_packed_emit_agrees.rs`.

---

## `0.116.2` — docs: CUTLASS does have `UE5M3`

Correction to two design notes, which said CUTLASS lacks the `UE5M3` scale type. At CUTLASS `4c307811`, `include/cutlass/float8.h` defines `float_ue5m3_t` (bias 15) and `mma_sm107_desc.hpp` gives it scale format 2; the sm100 descriptor's `ScaleFormat` enum lists only `UE4M3` and `UE8M0`. Docs only.

---

## `0.116.1` — `ParamKind::PtrArray` and `PtrExpr::FromArray`, a pointer array the host builds (ROADMAP U107)

A kernel parameter can now be an array of pointers the host fills before launch: each element names a bound buffer parameter of the array's element type and an element offset into it, and the kernel reads element `i` into a pointer local with `PtrExpr::FromArray`. The array is read-only to the kernel; its role says what the pointees allow, so a store through a pointer from a read array is refused statically, and effects and races follow every buffer the array may name. The interpreter checks each element at launch (a parameter that is not a matching, role-compatible buffer is refused), traps an index past the array, and bounds-checks each dereference against the named buffer. `ParamKind` and `PtrExpr` are `non_exhaustive`, so the change is additive and no `Stmt` changes. `unpopped-cpu-c` and the other emitters decline it by name. Adds ROADMAP row U107. Verified by `tests/kernel_ptr_array.rs` (nine tests), an effects test, and two seeded mutants (the role filter and the effects arm), each caught.

---

## `0.116.0` — **BREAKING**: `Stmt::TileConvert`, a tile converted between layouts (ROADMAP U108)

New statement `Stmt::TileConvert { d, a }`: element `(r, c)` of the tile `d` becomes element `(r, c)` of the tile `a`. A tile
states no layout in the IR, so no value changes; it marks where a target that holds the two tiles differently moves the
elements. The tiles agree in shape, element type, bit operation, TF32 marking and holder (subgroup or workgroup). The oracle
runs it; the C emitter declines it with the other tile statements. Verified by `tests/kernel_tile_convert.rs`.

---

## `0.115.1` — feat

`if constexpr` whose condition calls a `constexpr` function of the source's own constants now lifts only the taken arm (U90, CuTe 64). A call with a run-time argument, or a context that supplies values, keeps both arms.

---

## `0.115.0` — feat!

Pipeline role, scope and quit as schedule data (`ScheduleSpec::pipeline`, `PipelineSpec`), and a `PipelineState` value (stage count, index, phase, `advance`). Data only: no wait, no signal, no execution effect. Union rows CUDA 26 and Mojo 35.

---

## `0.114.0` — **BREAKING**: `Stmt::LoadGroup`, a whole-aggregate load (ROADMAP U52)

`Stmt::LoadGroup { group, buffer, byte_offset, members }` declares every local of a `LocalGroup` by reading a buffer: local `i` is the `members[i].elem` at byte `byte_offset + members[i].offset`, the mirror of `Stmt::StoreAggregate`. `KernelFn::resolve_aggregates` rewrites it into one `Stmt::Load` of a `Place::Raw` per member; the reads are separate, in member order, not atomic, and padding is not read. `check_kernel` refuses a group the function lacks, a member count other than the group's, and no member (`KernelError::AggregateStatement`). `Stmt` is exhaustive, so a downstream `match` needs an arm; `unpopped-cpu-c` and the interpreter decline an unresolved one by name. Effects report a read of the buffer. Verified by four new tests in `tests/kernel_aggregate_statements.rs` (a store-then-load round trip at a non-zero offset, the effects read, three malformed forms, the rewrite shape), the one-fixture-per-variant test, and two seeded mutants (member offset dropped; the effects read dropped), each caught. This closes shape A1 of U52.

---

## `0.113.0` — feat!: memory operands of Stmt::ExternCall (Triton 65, U105)

Breaking: `Stmt::ExternCall` gains a `places` field, and `ExternDecl` a `mem` field.

* `ExternDecl::mem` lists the memory operands of a declaration (`MemOperand`: an element type and a `MemAccess`), numbered
  after the scalar parameters in an asm template. `Effects::reads` and `writes` now mean the spaces those operands may
  be in, and the checker holds a declaration and a call to them.
* A call passes one `Place` per operand. A view is not a value: it stays `Place` arithmetic.
* The oracle and `unpopped-cpu-c` refuse a call with memory operands by name, and a reference beside them is refused.

---

## `0.112.1` — docs: ROADMAP row U104, pointers built inside a kernel (arrays of pointers, pointer and integer conversion)

Adds the ROADMAP row only; no IR, checker or emitter change. It schedules kernel-built pointer arrays and pointer/integer
conversion with a written memory space (union rows CUDA 76, Mojo 6, Slang 6, Triton 8) and lists what is out of the row.

---

## `0.112.0` — **BREAKING**: `Stmt::GatherTensor` and `Stmt::ScatterTensor`, four-row tensor-map copies

`Stmt` is exhaustive, so two new statements are a breaking addition. `GatherTensor` copies four program-chosen rows of a
two-dimensional tensor into a `Shared` tile and completes on an mbarrier, as `CopyTensor` does; `ScatterTensor` writes a
tile into four rows and joins the thread's bulk group, as `CopyTensorStore` does. The checker takes the rules of those two
(a readable or writable tensor, a `Shared` side of its element type, a 64-bit barrier, integer coordinates). There is no
reducing scatter. Only an NVIDIA emitter lowers either; the interpreter and `unpopped-cpu-c` refuse them by name.

---

## `0.111.0` — feat!: the 2:4 sparse matrix multiply is lowered by NVIDIA emitters only (U100)

* **Breaking:** a `Stmt::Mma` over an atom made with `MmaAtom::with_sparse_24` is no longer run by the interpreter or
  lowered by `unpopped-cpu-c`; both refuse it by name (`KernelTrap::Unsupported` and a `LowerError`). The checker still
  admits it, and only an NVIDIA emitter lowers it. Dense and block-scaled atoms are unchanged.

* `AccessMark::Cache(CacheOperator)`: `.ca`, `.cg`, `.cs`, `.lu`, `.cv` on a `MarkedLoad`; `.wb`, `.cg`, `.cs`, `.wt` on a
  `MarkedStore`. On a buffer element.
* `AccessMark::Evict(L1Eviction)`: an L1 eviction priority on either.

Both are hints. As with every marked access, only an NVIDIA emitter lowers them.

Breaking: `Stmt` gains two variants.

* `Stmt::StoreAsyncCluster`: one element stored into another block's `Shared` memory (`st.async`), or combined into it
  (`red.async`), completing its size in bytes on an `mbarrier` of that block.
* `Stmt::AsyncCopyArrive`: this block's `mbarrier` receives an arrival once the thread's earlier asynchronous copies
  have landed (`cp.async.mbarrier.arrive`).

Only an NVIDIA emitter lowers these. The interpreter and `unpopped-cpu-c` refuse them by name.

* `Stmt::Tcgen05Shift { d, lane, col, two_block }`: move the rows of an 8-column strip of tensor memory down by one, for the
  32 lanes from `lane`. The interpreter runs the one-block form and leaves row `lane` uninitialised, since PTX does not say
  what it holds; the two-block form is refused by name, and `unpopped-cpu-c` declines both.

* `Stmt::MmaRawDescriptor { op, a_desc, b_desc }`: a `Wgmma` or `Tcgen05Mma` whose operand descriptor words are `U64`
  expressions the kernel computes. The wrapped statement still names the memory it reads and keeps every rule of its own.
  Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name.

---

## `0.110.0` — **BREAKING**: `QualOp::Tan`, an approximate tangent; `__tanf` lifts

`QualOp` is exhaustive, so `QualOp::Tan` is a breaking addition; `ApproxSpelling::Tanf` joins it. The C-family walker lifts
`__tanf(x)` as an `approx` tangent. Its ulp bound is reported as unknown; `numerics::approx_within` checks it with the
absolute tolerance `numerics::TAN_APPROX_ABS`, for an operand in `[-pi/4, pi/4]` only (this crate's tolerance, not a vendor
figure). `unpopped-cpu-c` declines it by name.

`check_kernel` now admits `F8E3M4` as a buffer element, scalar parameter, local and allocation, as it already did `F8UE4M3`:
the byte is held and copied, and the value is read and written through a `Cast`. Both are still refused as the compute type.
An emitter that relied on `check_kernel` to stop `F8E3M4` must decline it itself (`unpopped-cpu-c` does).

**Fix, breaking:** `check_kernel` admitted arithmetic directly on a stored `F8UE4M3` value. It is now
`TypeError::OpNotComputed`, for `F8E3M4` too; `Cast` the value to a compute float first. `Cast`, `Select` and `Bitcast` are
unchanged.

Verified on all 256 `F8E3M4` codes against a decode written from the format statement
(`crates/unpopped/tests/kernel_e3m4_storage.rs`).

---

## `0.109.0` — feat!: bulk copies into another block or a peer device, and their reduce-on-store forms (U94)

Breaking: `Stmt` gains two variants.

* `Stmt::CopyBulkReduce`: a bulk copy from `Shared` into global memory (this device's or a peer's) that combines each
  element with an `AtomicOp` (`cp.reduce.async.bulk`). It joins the same bulk group as `CopyBulkStore`.
* `Stmt::CopyBulkCluster`: a bulk copy into another block's `Shared` memory, plain or reducing, completing on an
  `mbarrier` of that block.
* `Stmt::CopyBulkStore` now accepts a `Place::Peer` destination.

Only an NVIDIA emitter lowers these. The interpreter and `unpopped-cpu-c` refuse them by name.

---

## `0.108.0` — **BREAKING**: `Numerics::max_ulp`, a stated accuracy bound on a qualified node (ROADMAP U91)

`Numerics` gains `max_ulp: Option<NonZeroU32>`, the accuracy the source states for the node's result in whole ULPs. A struct
literal of `Numerics` without `..Numerics::default()` no longer compiles. The bound is stored, not combined:
`contract::ulp_bound` reports a body holding one as unknown, and the oracle is unaffected. Lowering passes it through for the
correctly rounded operations (`QualOp::meets_stated_ulp`) and declines it on every other node. A document without the field
loads with `None`. Verified by `tests/numerics_stated_ulp.rs`.

---

## `0.107.0` — **BREAKING**: tensor-map copies, tile prefetch, and changing a tensor map

`Stmt::CopyTensor { dst, src, map, coords, bar }` copies one tile of the tensor in buffer `src` into a `Shared` array,
taking the shape from a host-built 128-byte tensor map and completing on an `mbarrier`; `Stmt::PrefetchTensor` brings
the same tile into L2 (ROADMAP U82). `Stmt::CopyTensorStore` is the other direction, from `Shared` into the tensor,
joining the thread's bulk group, with an optional reduce operation. Both copies have the im2col mode (`im2col_offsets`
on the load, `im2col` on the store).

`Stmt::TensorMapReplace { map, field }` changes one `TensorMapField` of a tensor map in global or `Shared` memory
(`tensormap.replace`). `Stmt::TensorMapFence { scope, acquire }` is the release or acquire between ordinary accesses
and the tensormap proxy, and `Stmt::TensorMapCopyFence { dst, src, scope }` copies a map from `Shared` to global
memory and releases it (`tensormap.cp_fenceproxy`).

Only an NVIDIA emitter lowers these: the CPU interpreter and `unpopped-cpu-c` refuse them by name. An exhaustive match
on `Stmt` needs six new arms.

---

## `0.106.1` — `unpopped-convert`: `if constexpr` over the source's own constants lifts only the taken arm

`lift_kernel` and its variants now evaluate the condition of an `if constexpr` when it is made of the source's own
constants (literals, `constexpr` and `const` constants, `sizeof`, arithmetic and comparisons over them), and lift only
the arm it chooses, so an untaken arm that cannot be lifted no longer declines the kernel. Both arms are lifted, as
before, for a plain `if`, for a condition that is not such a constant, and when the `LiftContext` supplies template
arguments, macros or struct layouts.

Checked under the interpreter, with an untaken arm that cannot be lifted.

---

## `0.106.0` — **BREAKING**: `unpopped-autodiff`, reverse mode of launched kernels

`reverse` and `reverse_module` now differentiate a launched kernel. Many threads may read one input element or the same
scalar, so every gradient is added with a relaxed atomic add: the order of the additions is unspecified, a float
scalar's gradient buffer is read-write and its gradient is added to what is there, and a gradient that is `F16` or `Bf16`
is refused. Barriers, collectives and atomics in the differentiated kernel stay refused. A kernel that was refused
before is now accepted, and a launched kernel is the only case whose parameter roles differ.

Also fixed: the interpreter refused a float atomic add whose operand was computed (not loaded) with "a non-integer
atomic operand".

Checked by running the results: reverse mode is the transpose of forward mode for kernels whose threads share an input
element and a scalar, in `F32` and `F64`, with and without a loop in each thread, and one gradient is checked against
the sum written by hand.

---

## `0.105.0` — **BREAKING**: `Stmt::WorkRequest` in a clustered launch; results of the grid-sharing statements differ between blocks

`Stmt::WorkRequest` now says what it does in a launch with clusters (Triton union row 60, ROADMAP U93): a whole cluster is
taken over, all blocks of the asking cluster execute the statement together, `granted` is the same in all of them, and each
receives the index of the block at its own place in the taken cluster. `check_kernel` refuses one whose control depends on
the block index there. No new statement; only an NVIDIA emitter lowers it, as before.

`check_kernel` treats the results of `Stmt::WorkRequest`, `Stmt::StreamKShare` and `GridRegisterOp::Take` as differing
between blocks: a barrier across blocks under `if` on one of them is `KernelError::BarrierDivergent`. Verified in
`tests/kernel_grid_work.rs`.

---

## `0.104.1` — feat: MemorySpace::Generic, a pointer whose memory kind is decided at run time (U87)

A pointer local declared `LocalDecl::pointer(elem, MemorySpace::Generic)` may be set to point into global, shared,
private or constant memory, and which one it holds can differ between threads and change while the kernel runs. The
checker, the interpreter and `unpopped-cpu-c` take it. A pointer of one space still cannot be set from a `Generic` one,
and no allocation can be declared `Generic`. A store through such a pointer is refused if any memory it may name is
read-only. Arrays of pointers and pointer/integer conversion are not part of this.

---

## `0.104.0` — **BREAKING**: `Stmt::MbarCluster` and `Stmt::CopyBulkMulticast`, barrier operations and bulk copies that reach other blocks of a cluster

`Stmt::MbarCluster { bar, op, target }` applies an `mbarrier` arrive (with or without `expect_tx`), expect-tx or
complete-tx to the barrier at the same offset in another block of the cluster (`MbarClusterTarget::Block`) or in every
block a mask names (`MbarClusterTarget::Mask`, the `.multicast::cluster::32b` form). `Stmt::CopyBulkMulticast` is the
bulk copy from global to shared memory with `.multicast::cluster`. Only an NVIDIA emitter lowers them; the interpreter
and `unpopped-cpu-c` refuse them by name. The tensor-map form of the multicast copy is not modelled. Breaking because
`Stmt` gains two variants. ROADMAP U93, U83.

`Stmt::Tcgen05CommitMulticast { bar, cta_mask, mask32 }` is `tcgen05.commit` with `.multicast::cluster` (PTX ISA 9.5
9.7.18.12.1): after the thread's earlier asynchronous `tcgen05` operations complete, one arrival on the `mbarrier` at the
same offset as `bar` in every block of the cluster that the `U32` `cta_mask` names. `mask32` picks the `::32b` form over
the `::16b` one. The checker requires a launch that names clusters and a 64-bit `Shared` barrier. Only an NVIDIA emitter
lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. `.sync_restrict::shared::read::mma::a` is not
modelled. Breaking because `Stmt` gains a variant. ROADMAP U95.

---

## `0.103.0` — **BREAKING**: `Stmt::StreamKShare`, `Stmt::WorkRequest` and `Stmt::GridRegisters`, sharing work and registers between the blocks of a grid

Three statements that only an NVIDIA emitter lowers; the reference interpreter and `unpopped-cpu-c` refuse each by name.

- `Stmt::StreamKShare` gives a block its contiguous run of the contracted-axis steps of all the output tiles. `WorkDivision::StreamK` stays a hint on the schedule.
- `Stmt::WorkRequest` asks to take over a block of the launch that has not started (cluster launch control).
- `Stmt::GridRegisters` takes registers from, or gives them to, a pool shared by the blocks of a grid, with the new `GridRegisterOp`. A role is a branch on the block index.

New `KernelError::GridWorkUnsupported`. Verified by the checker's type, count and divergence rules and by the refusals (`tests/kernel_grid_work.rs` in `unpopped` and `unpopped-cpu-c`).

---

## `0.102.1` — tests for the shader clock, persistent kernels and warp specialization (Slang row 56, Triton rows 51 and 58)

Tests only; no API change. Two clock reads (`Stmt::ReadCounter`) subtract to a `U64` elapsed count. A kernel whose two
warpgroups take a producer and a consumer role, each with its own `Stmt::RegisterBudget` count, joined by a named barrier,
runs in the reference interpreter; without the consumer's wait it does not. The whole-tile persistent loop test now names the
Triton row it covers. Stream-K work division and cluster launch control are not covered here.

---

## `0.102.0` — **BREAKING**: `Stmt::AtomicLoad` and `Stmt::AtomicStore`, ordered atomic accesses for NVIDIA emitters

An atomic read or write of one element with a `MemoryOrder` and a scope, on a buffer or a `Shared` element of an
integer, `F32` or `F64` type. A load takes `Relaxed`, `Acquire` or `SeqCst`; a store `Relaxed`, `Release` or `SeqCst`.
Union rows Slang 29 and Triton 29, the load and store parts.

- Only an NVIDIA emitter lowers them. The reference interpreter and `unpopped-cpu-c` refuse each by name, so the tests
  pin checker rules and refusals, not values.
- The value of an `AtomicLoad` is treated as thread-divergent.
- Breaking because `Stmt` is exhaustive: every consumer's `match` needs the two arms.

---

## `0.101.2` — feature

`unpopped::kernel_invoke`: `invoke_one(body)` lowers a source `invoke_one` on a subgroup to `if (LaneId == 0) { body }`, and
`check_invoke_one(kernel, &call)` declines it unless every lane of the subgroup reaches the call. No new statement.

---

## `0.101.1` — `ScheduleHint::Interleave`, a hint to interleave a block's subgroups in phases

`ScheduleHint::Interleave { phases }` asks the target to run the block's subgroups in `phases` staggered phases, so one
waits on memory while another does arithmetic. Like every scheduling hint it changes no result and adds no
synchronisation; `phases` below 2 is refused. `ScheduleHint` is `non_exhaustive`, so this is additive. Verified in the
oracle (same bytes with and without the hint) and by the checker's refusals.

---

## `0.101.0` — **BREAKING**: `Stmt::CopyBulkStore`, `BulkCommit` and `BulkWait`, a bulk copy from shared to global memory

ROADMAP U88. `Stmt::CopyBulkStore { dst, src, elems }` is `cp.async.bulk.global.shared::cta.bulk_group`: one thread
copies a multiple of 16 bytes from `Shared` to a global buffer. `Stmt::BulkCommit` closes the thread's open copies into
a group and `Stmt::BulkWait { pending }` waits for the older groups; these groups are separate from the `cp.async` ones.
The launch interpreter runs all three and traps an access to a destination before the wait
(`KernelTrap::BulkStoreRace`, new), a store to a source before the wait, a missing proxy fence on either side, and a
copy never waited for. `unpopped-cpu-c` refuses them. The `.read` form of the wait is not modelled. Breaking:
`Stmt` has three new variants.

---

## `0.100.0` — **BREAKING**: `Stmt::RegisterBudget`, a register budget per warpgroup inside one block

`Stmt::RegisterBudget { regs_per_thread }` says how many registers each thread of each warpgroup may use from that point
(PTX `setmaxnreg`). The registers move between the warpgroups of one block only. Every thread executes it together, in a
launch of whole warpgroups, with one count per warpgroup, each a multiple of 8 from 24 to 256; the new error is
`KernelError::RegisterBudgetUnsupported`. It changes no value, so the oracle and `unpopped-cpu-c` ignore it. Verified by
an exchange between two warpgroups against a hand reference (with a wrong-partner mutant), the checker's refusals, and the
C being identical with and without the statement.

---

## `0.99.0` — **BREAKING**: `Stmt::BindlessLoad` and `Stmt::BindlessStore`, buffer access through a runtime handle (Slang row 9)

A handle is a `U32` index into a table of buffer parameters that the statement names: it holds no address, and a kernel
may keep it in a buffer or compute it. The table's entries share one element type and one stated rank. Unless the
statement sets `nonuniform`, the lanes of a subgroup must pass the same handle, and `check_kernel` refuses one it cannot
show to be so. The interpreter traps a handle past the table (`KernelTrap::BindlessHandle`); `unpopped-cpu-c` refuses
both statements by name. Both enum additions are breaking for an exhaustive match. Textures through a handle are not part
of this.

---

## `0.98.0` — **BREAKING**: `Stmt::MaskedSync`, `Stmt::MaskedCollective`, a split cluster barrier and a `Cluster` collective

* `Stmt::MaskedSync { members }`: a barrier of the lanes of a subgroup that a `U32` mask names. It may sit under
  thread-dependent control.
* `Stmt::MaskedCollective { kind, value, result, members }`: `Shuffle`, `Reduce`, `Scan` or `Broadcast` over those
  lanes. A labeled, binary or tiled partition is such a mask.
* `BarrierKind::ClusterArrive { relaxed }` and `BarrierKind::ClusterWait`: the cluster barrier split in two, each
  arrive paired with a later wait in the same block of statements.
* `Stmt::Collective` takes `Scope::Cluster` for `Reduce`, `Scan` and `Broadcast`.
* New `KernelError::ParticipantsUnsupported`.

All four are checked, and lowered by an NVIDIA emitter only: the reference interpreter and `unpopped-cpu-c` refuse
each by name.

**Fixed:** a call (or a `sync` extern) that reaches a cross-block synchronization could sit under a branch on
`BlockIdx`, so that some blocks of a cluster or device never arrived. `check_module` now refuses it with
`BarrierDivergent`.

---

## `0.97.0` — **BREAKING**: `Stmt::MbarExpectTx`, `MbarTestWait` and `MbarInitFence` (U89)

Three `mbarrier` statements (ROADMAP U89): `Stmt::MbarExpectTx` adds to the transaction count without arriving,
`Stmt::MbarTestWait` asks whether a phase has completed without blocking and binds a `Bool` local, and
`Stmt::MbarInitFence` publishes initialised barriers to the cluster (it does nothing in the interpreter).
`unpopped-cpu-c` refuses all three. `Stmt` is exhaustive, so a `match` over it needs the new arms.

---

## `0.96.0` — **BREAKING**: `Stmt::MarkedLoad` and `Stmt::MarkedStore`, volatile and coherent accesses for NVIDIA emitters

A plain read or write can now carry an `AccessMark`: `Volatile` (CUDA and Triton `volatile`) on a buffer or a `Shared`
element, or `Coherent` (Slang `globallycoherent`) on a buffer. Union rows Slang 11 and the `volatile` part of Triton 9;
cache hints on plain accesses are not here.

- Only an NVIDIA emitter lowers them. The reference interpreter and `unpopped-cpu-c` refuse each by name, so the tests
  pin checker rules and refusals, not values.
- The value of a `MarkedLoad` is treated as thread-divergent.
- Breaking because `Stmt` is exhaustive: every consumer's `match` needs the two arms.

The kernel-body walker ignored `volatile`, so `volatile float* p` (and the cast, local, helper-parameter and `typedef`
forms) lifted as a plain access that a backend may remove or merge. It now declines by name. `asm volatile` is
unchanged. Lifting to `Stmt::MarkedLoad` and `Stmt::MarkedStore` is not done here.

---

## `0.95.2` — test: a whole-tile persistent loop with a caller-stated block count

- A kernel in which a caller-stated number of resident blocks loop over whole tiles, run for 1, 3, 7 and 10 blocks against a hand reference, with a wrong-stride mutant. Union row CUDA 13, the persistent part. Test only.

---

## `0.95.1` — `unpopped-autodiff` takes custom derivatives (Slang union row 49)

A `CustomDerivative` names, for one function of a module, a forward derivative, a reverse derivative or both. `forward_module_with` and `reverse_module_with` use them for every call of that function and run its body only for its values; a mode with none supplied differentiates the body as before. The functions involved take scalar parameters only, and a derivative with the wrong signature is refused with the new `AutodiffError::CustomDerivative` (`tests/custom_derivatives.rs`).

`reverse_module(&module, entry, &wrt)` differentiates a kernel that calls other functions of its module. Each call is replaced by the body of its callee over new locals, so the result is one function and the reverse sweep needs no rule of its own for a call. Recursive functions, callees with allocations or early returns, and more than 1024 calls after inlining are refused (`tests/reverse_through_calls.rs`, checked as the transpose of `forward_module`).

`reverse` differentiates a counted loop pass by pass, nested loops and branches inside them included. What each pass keeps, its counter included, goes into `Private` allocations of the produced function, so a kernel with a loop runs under the oracle with a one-thread launch. Bounds that are not integer constants, loops making more than 65536 passes, `While` and early exits are refused (`tests/reverse_matches_forward.rs`).

---

## `0.95.0` — **BREAKING**: `Stmt::ReadCounter`, hardware counter reads, for NVIDIA emitters

- `Stmt::ReadCounter { counter, result }` with `HardwareCounter::{SmId, Clock, GlobalTimer}` (`U32`, `U64`, `U64`). A new `Stmt` variant, so an exhaustive match needs an arm.
- The result is treated as thread-dependent by the uniformity rules.
- Only an NVIDIA emitter lowers it. The reference interpreter and `unpopped-cpu-c` refuse it by name.
- Union rows: the register reads of CUDA 90, CuTe 28, Mojo 2 and ThunderKittens 44.

---

## `0.94.0` — **BREAKING**: `Stmt::Tcgen05Cp`, `tcgen05.cp` from shared memory into tensor memory (NVIDIA only)

New statement `Stmt::Tcgen05Cp` (ROADMAP U86) with `Tcgen05CpShape` (`.128x256b`, `.128x128b`, `.4x256b`,
`.64x128b.warpx2::02_13`, `.64x128b.warpx2::01_23`, `.32x128b.warpx4`: each shape carries the multicast PTX requires of
it, so no other pairing can be written), `Tcgen05CpUnpack` (the 4-bit and 6-bit to 8-bit decompressions) and
`two_block` (`.cta_group::2`). `check_kernel` requires a `Shared` source with a descriptor layout, a tensor destination
with the columns the shape fills, and one `.cta_group` for every `tcgen05` product and copy of a kernel (so a
`Tcgen05Mma` beside a two-block operation is now refused). **Only an NVIDIA emitter lowers it**: the interpreter returns
`KernelTrap::Unsupported` and `unpopped-cpu-c` declines it, both naming the statement. Which source byte lands on which
tensor-memory lane and word is not in the PTX text and is not modelled. Breaking for an exhaustive match on `Stmt`.
Not built: `tcgen05.shift`, `tcgen05.st`.

Sources: PTX ISA 9.5 sections 9.7.18.2.3, 9.7.18.6.2 and 9.7.18.9.

---

## `0.93.0` — **BREAKING**: `Stmt::Tcgen05MmaPair`, the `tcgen05.mma` run jointly by two blocks (NVIDIA only)

New statement `Stmt::Tcgen05MmaPair` (ROADMAP U85): `tcgen05.mma.cta_group::2`, one `m x n` product (`m` 128 or 256, `n` a
multiple of 16 up to 256; of 32 for 8-bit integers and for a transposed 8-bit `B`) run by the two blocks of a pair in a
cluster, each holding `m / 2` rows of `A`, `n / 2` columns of `B` and `m / 2` rows of `D`. Dense `.kind::f16`, `tf32`,
`f8f6f4` and `i8`. `check_kernel` requires clusters of an even number of blocks and no `Stmt::Tcgen05Mma` in the same
kernel (every `tcgen05` instruction of a kernel takes the same `.cta_group`, so an emitter spells that kernel's alloc,
dealloc, relinquish and commit with `::2` too). **Only an NVIDIA emitter lowers it**: the interpreter returns
`KernelTrap::Unsupported` and `unpopped-cpu-c` declines it, both naming the statement. It is a new variant and not a flag
on `Tcgen05Mma`, so an emitter that matches `Tcgen05Mma { .. }` cannot spell the one-block instruction for it by mistake.
Breaking for an exhaustive match on `Stmt`. Not modelled: sparse and `.ws` forms, block scaling, the eight-word
`disable-output-lane` vector, tensor-memory `A`, `K = 64`.

Sources: PTX ISA 9.5 sections 9.7.18.5 and 9.7.18.10, Tables 50, 57 and 65; the per-block split of `A` and `B` is from
CUTLASS `mma_traits_sm100.hpp` at `5c179edeb3e2` (BSD-3-Clause, facts only), one source.

---

## `0.92.0` — **BREAKING**: `check_kernel` refuses three tile programs it accepted

`MemorySpace::WorkgroupTile` (`AllocDecl::workgroup_tile`) is an opaque tile held by the whole block instead of one
subgroup, used by the same `TileLoad`, `TileMma`, `TileFill` and `TileStore` statements. The tiles of one `TileMma`
have one holder. IR, checker and oracle: in the oracle a `TileStore` is written once, by the block's first thread. No
emitter in this repository spells it. `MemorySpace::is_tile` answers for both kinds. Tests: `tests/kernel_tile_workgroup.rs`.

Three programs passed the checker and had no single meaning. A tile statement with an operand (place index, row stride,
origin or fill value) that differs between the holders of the tile left each lane with a different tile, and a
`TileStore` wrote only the first lane's. A tile statement after a `Return` that some holders took could silently skip
the store. A `Tile` or `Tensor` allocation passed to a callee as a buffer was reached there with ordinary loads and
stores. All three are now refused. Tests: `tests/kernel_tile_workgroup.rs`.

---

## `0.91.4` — `CollectiveKind::MatchAll` and `VoteKind::BallotWord`, for NVIDIA emitters

- `CollectiveKind::MatchAll`: a subgroup's all-equal match; each lane receives the mask of all lanes when every value has the same bits, else `0`.
- `VoteKind::BallotWord(w)`, `w` in `0..=3`: one word of a ballot wider than 32 lanes.
- Only an NVIDIA emitter lowers these. The reference interpreter and `unpopped-cpu-c` refuse them by name. Both enums are `non_exhaustive`.
- Union rows: part of Slang 21 and the `match_all` part of CUDA 29, CuTe 50 and Mojo 22.

- `check_kernel` admits a `Full` `Barrier` of `Warpgroup` scope in a launch of whole warpgroups (32-lane subgroups, block `[x, 1, 1]`, `x` a multiple of 128). Named barriers, fences and atomics at that scope stay refused.
- Only an NVIDIA emitter lowers it. The reference interpreter and `unpopped-cpu-c` refuse it by name.
- Union row ThunderKittens 12.

---

## `0.91.3` — `unpopped_autodiff::forward_module`, forward mode through calls (Slang union row 49)

`unpopped_autodiff::forward_module(&module, entry, &wrt)` differentiates a kernel that uses `Call` or `CallTuple`: each call becomes a call of the callee's derivative, which returns the original values and then their tangents. Scalar, buffer, allocation, struct and group arguments are covered; recursive functions are refused by name. Both `forward` and `forward_module` now differentiate floating-point allocations and the `Sum` reduction collective. Tests compare the tangents with central differences of the original module under the oracle (`tests/forward_through_calls.rs`, `tests/forward_allocations.rs`).

`forward` and `forward_module` accept `F16`, `Bf16`, `F32` and `F64` locals, buffers, allocations, parameters and results together in one function; the compute type is still `F32` or `F64`. A tangent has the type of its value, a float-to-float `Cast` converts the tangent too, and the constants in derivative formulas are made in the operation's type (an `F64` constant in an `F32` function is spelled by its bits, so it is not rounded to `F32` first). Saturating conversions and conversions to other float types are refused where they carry a derivative. Tests run every formula in both widths under the oracle and require the same slope (`tests/forward_mixed_floats.rs`).

`reverse` differentiates a branch along the arm that ran, nested branches included: the condition's value is kept for the reverse sweep, and a local declared inside an arm is declared at the top of the produced function so that sweep can read it. Loops and early exits are still refused (`tests/reverse_matches_forward.rs`).

`reverse(&kernel, &wrt)` returns a kernel that runs the original and then computes the gradient: an output's adjoint buffer holds the seed and is consumed, an input's gradient is added to its adjoint buffer, and a float scalar parameter's gradient is written to a one-element buffer. It covers one thread running `Let`, `Assign`, `Load`, `Store` and `If`; a launched kernel, allocations, loops, early exits, calls, collectives and read-write float buffers are refused by name. The partial derivatives come from the forward-mode rules. Tests require reverse mode to be the transpose of forward mode under the oracle, and check one case against central differences (`tests/reverse_matches_forward.rs`).

---

## `0.91.2` — `DeviceLimits` and `check_device_limits`, a fit check from what any device reports

`capability::DeviceLimits` holds the per-axis block maximum, the threads per block, the shared bytes per block and the
subgroup size range, all of which a Vulkan device reports (`TargetCapabilities::from_queried` also asks for per-SM figures
it does not). `kernel_interface::check_device_limits` checks a kernel against it and returns a `DeviceFit`, or a
`DeviceLimitError` naming the first limit that fails. Grid and cluster limits are not checked. Additive.

---

## `0.91.1` — convert: a conversion to C `bool` is `!= 0` on every route

`unpopped-convert`'s kernel-body walker holds a `bool` as a byte and normalised it to 0 or 1 only in a `bool b = e;`
declaration. Everywhere else the value was **truncated to the low byte, silently**: with `n = 256`, `(bool)n`,
`static_cast<bool>(n)`, `bool(n)`, `b = n`, `b += n`, an alias of `bool`, a `bool` helper parameter or return value, a
`bool` struct field or array element, and a store through a `bool*` all gave 0 where C gives 1; a `bool` template
argument given as a number kept the number. Also affected: a constant index such as `s.v[(bool)5]`, which picked the
wrong element. All of these now give 1 for any non-zero value. Lifted kernels that convert to `bool` change shape (a
comparison before the byte cast). Verified by oracle runs in `tests/kernel_body_bool_conversions.rs` (zero stays false
as the control) and `tests/kernel_body_param_index_fold.rs`. Not covered: a store through a pointer computed from a
`bool*` (a byte-offset place), and a `bool` template argument written as an expression rather than a literal.

---

## `0.91.0` — **BREAKING**: `QualOp::Sin`, an approximate sine; `__sinf` lifts

`QualOp` gains the variant `Sin` (the enum is exhaustive, so a `match` on it needs the new arm) and `ApproxSpelling` gains
`Sinf`. The C-family kernel-body walker lifts `__sinf(x)` as an `approx` sine that records its spelling. `ulp_bound` reports
an approximate sine as unknown. `approx_within` checks it with the absolute tolerance `numerics::SIN_APPROX_ABS`, for an
operand in `[-pi, pi]` only; that is this crate's tolerance, not a vendor figure. `unpopped-cpu-c` declines it by name.

---

## `0.90.2` — new crate `unpopped-autodiff`, forward-mode differentiation of a kernel (Slang union row 49, first slice)

`unpopped_autodiff::forward(&kernel, &wrt)` returns a kernel that computes the original values and their derivative along the parameters in `wrt`, with one tangent parameter appended for each. It covers `F32`/`F64` kernels of `Let`, `Assign`, `Load`, `Store`, the masked forms, `If`, `For` and `While`, arithmetic and the smooth unary functions; everything else is refused by name. Reverse mode is not built. Tests compare the tangents with central differences of the original kernel under the oracle (`tests/forward_matches_differences.rs`).

---

## `0.90.1` — a `Private` array passed to a callee is spelled in C

`unpopped_cpu_c::lower_module` declined a `CallArg::Alloc` naming a `Private` allocation, which `check_module` admits and the oracle
runs. It now passes the calling thread's slice of the array, with the same one-dimensional shape and stride a `Shared` array gets.
Compiled and run against `run_launch_module`, with two seeded mutants of the slice offset caught
(`kernel_module_emit_agrees.rs`).

---

## `0.90.0` — **BREAKING**: `Stmt::LetGroup`, `AssignGroup` and `StoreAggregate` move a whole aggregate in one statement (Slang union row 36)

Three new statements (`Stmt` is exhaustive, so a consumer that matches it needs an arm), the `AggregateMember` type and `KernelError::AggregateStatement`. `LetGroup` declares every local of a `LocalGroup` from one aggregate value; `AssignGroup` replaces it, reading every leaf before writing any, so a swap swaps; `StoreAggregate` writes leaf `i` to byte `byte_offset + members[i].offset` (a `U32` offset; separate, non-atomic writes; padding untouched). `KernelFn::resolve_aggregates` rewrites them into `Let`, `Assign` and `Store`, adding temporaries only when the value reads the group, so the oracle evaluates nothing new; `unpopped-cpu-c` refuses one it is handed unresolved. There is no whole-aggregate load. Tests: `tests/kernel_aggregate_statements.rs`.

---

## `0.89.2` — `oracle::evaluate_onto`, the oracle over a pre-filled destination (E11)

Added `oracle::evaluate_onto(plan, operands, inputs, params, outputs)`: `evaluate` for an elementwise plan, writing into
the caller's output buffers instead of zeroed ones. A gather's `OobPolicy::Skip` now shows as the kept value and
`ZeroFill` as zero; a scatter keeps the cells it does not target and combines into the ones it does. `evaluate` is
unchanged. Verified by `tests/oracle_evaluate_onto.rs`.

Repeated lines are removed from `docs/design-u9c-place-ptr.md`. No code change.

---

## `0.89.1` — refactor: smaller C-family walker function (U39)

`cp_async_copy` in `unpopped-convert` is under 50 code lines. No behaviour change.

A field array size, a `memcpy` byte count, a `#pragma unroll` count and a tile width written as `0x8`, `0b1000` or `0'10`
now lift as the C++ value; before, they declined. A separator that is not between two digits, a digit outside the radix or
a signed count still declines. Oracle runs: `kernel_body_count_literals.rs` (field sizes and `memcpy` counts).

---

## `0.89.0` — **BREAKING**: `ElementKind::Fp8E4M3B15`, the reserved dtype `f8e4m3b15` (KISS-CLASSIFY-6.1-0021; Triton union row 35)

`Cargo.lock` takes `serde`, `serde_core` and `serde_derive` 1.0.230; 1.0.229 is yanked.

Test-only; no library code changed. `tests/kernel_aggregate_in_memory.rs` writes a `{ u32, u64, u32 }` struct to a byte buffer field by field (`ScalarExpr::Field` of an `Aggregate`, one of them chosen by a `Select` of two) through `Place::Raw` at the offsets `block_layout::member_offsets` derives, reads one back through locals, and compares every word, padding included, with values worked by hand. So an aggregate in memory is expressible today; there is still no aggregate-typed local and no one statement that stores a whole aggregate.

`ElementKind` gains `Fp8E4M3B15` (Triton `float8e4b15`: FP8 E4M3 with exponent bias 15), token `f8e4m3b15`, appended after `F8UE4M3` as KISS orders it. It is **reserved**, on the same terms as `Fp8E4M3FNUZ`: recognized on parse and distinguished from an unknown token, a typed decline in any `structure_key` dtype position, refused by the plan gate, declined by `unpopped-cpu-c`. `ElementKind::ALL` grows from 35 to 36 entries (35 distinct tokens, `F32Strict` still folds to `f32`). The enum is exhaustive on purpose, so a downstream `match` on `ElementKind` no longer compiles until it names the new variant.

The vendored KISS `dtype_manifest.json` and `structure_key_vectors.json` are re-taken verbatim from KISS `cc436a2` (0.25.0): each `git hash-object` equals the KISS blob, 0 CR bytes; `kiss/README.md` and the length and FNV pins in `kiss_byte_match.rs` name the commit. `kiss_dtype_manifest.rs` pins the new spelling by identity and counts 35 §6.1 rows. Reserved means no computation semantics: no oracle size, no emitter carrier, no cast.

`ScheduleHint::LoopWarpSpecialize` marks the innermost enclosing `For` or `While` as warp-specialized (Triton `tl.range(warp_specialize=True)`). It states no partition, warp count or register budget and changes no result: the oracle and `unpopped-cpu-c` ignore it, and no emitter lowers it. `check_kernel` refuses it outside a loop with `KernelError::ScheduleHint`, as it does `Loop`. It is a variant of its own so `ScheduleHint::Loop` keeps its fields; `ScheduleHint` is `non_exhaustive`, so this is additive. With 0.81.2's `Loop` attributes this closes the loop-attribute list of row 43. Tests in `tests/schedule_hint.rs`: it passes the check, runs to the same result as an unhinted loop, round-trips through serde, and is refused outside a loop.

---

## `0.88.1` — docs: notes consolidated; affected versions of the 0.81.3 constant fixes

Per-item notes now live in the private review record and the crate documentation. Comments and documents only.

Affected versions of what 0.81.3 fixed, wrong values returned: unsigned constant operations in float kernels in the oracle, 0.78.3 to 0.81.2; array sizes from constant locals in the converter, 0.56.12 to 0.81.2; some signed literals and enumerator initialisers in the converter, in versions from 0.56.12 to 0.81.2 (it varies by expression).

---

## `0.88.0` — **BREAKING**: an approximate cosine's bound is now reported as unknown

`contract::ulp_bound` and `ulp_bound_measured_for` report an unknown bound (`f64::INFINITY`, the answer a non-CUDA target already gets) for a body holding an approximate cosine (`Qualified(Cos)` with `approx` set). `precision_of` therefore reports `("approximate", None)` and `oracle::required_fidelity` returns `None`. The plain cosine (2 ulps) and every other rating are unchanged. Test: `approx_cos_bound_unknown.rs`.

Such a count now declines with `NotYetLifted`, and the message names the literal. A plain decimal count, and `0` itself, lift. Test: `a_leading_zero_cp_async_count_declines_and_names_the_literal` in `kernel_body_decode.rs`.

`lift_scan` and `lift_reduction` now lift an ascending loop only when its condition is `i < bound` or `bound > i` with `bound` one operand (a name, a literal, a member or a call, parenthesised or not). A loop such as `i < k - 1`, `i <= k`, `i < k / 2` or `i != k` declines. Tests: `reduce_scan_loop_steps.rs`.

`lift_scan` and `lift_reduction` read a loop's direction, step, start and bound shape, and no more: a descending loop's start name (`k - 1`) and an ascending loop's bound are not compared with the row's extent, which is not known when the loop is lifted. The rustdoc on `consecutive_loop` and the ROADMAP U77 row now say so. No behaviour change.

---

## `0.87.0` — **BREAKING**: `TileLoad` and `TileStore` gain `transpose`

`Stmt::TileLoad` and `Stmt::TileStore` gain `transpose: bool` (serde default false, omitted when false, so a document written before the field loads unchanged). With it set, tile element `(r, c)` is read from (written to) `src + (origin[0] + c) * elements_per_row + origin[1] + r`, i.e. the source or destination region with its axes swapped; the accesses are the same logged loads and stores at other offsets. Oracle and IR only; serial C still declines the tile statements. Every full `TileLoad` or `TileStore` literal needs `transpose: false`. Verified by four new tests in `kernel_tile.rs` (a square transposed load, a non-square one feeding a product, a transposed store, the serde shape); with the swap removed from the oracle the first three fail.

---

## `0.86.0` — **BREAKING**: `Tcgen05Mma::block_scale`, block-scaled `tcgen05.mma` in the oracle

`Stmt::Tcgen05Mma` gains `block_scale: Option<Tcgen05BlockScale>` (new types `Tcgen05BlockScale` and `Tcgen05ScaleKind`): the
`.kind::mxf8f6f4` (`K = 32`, one `ue8m0` scale per row), `.kind::mxf4` (`K = 64`, packed FP4, two scales) and
`.kind::mxf4nvf4` (`K = 64`, two or four scales, `ue8m0` or `ue4m3`) products, with the scale matrices read from tensor memory
at the word and byte the PTX ISA 9.5 figures give (`SFA_ID`, `SFB_ID`, lane `l` of column `c` is row or column `32 c + l`). The
oracle traps `TmemMisuse` when the scale of `B` is not duplicated to all four 32-lane partitions. Not built: the 128-lane
`sm_107f` layout, the `K = 96` and `K = 128/256` block forms, `ue5m3`, `m = 64`, six-bit types. IR and oracle only; serial C
refuses. Checked by `kernel_tcgen05_block_scaled.rs` against a reference written from the figures; five seeded mutations of the
scale read (chunk index, column, byte offset, partition check) each turn it red.

---

## `0.85.0` — **BREAKING**: `Access::Im2Col` and `Schedule::Im2Col` pad each side of an axis separately

The `pad` field of both is now `pad_lo` and `pad_hi`, matching `Access::Window` and KISS `padding_lo`/`padding_hi`
(ROADMAP U36). `OpDef::im2col_2d` keeps its signature and pads both sides alike; `OpDef::im2col_2d_padded` is new and
takes the two sides. The oracle and the shape oracle use `pad_lo + pad_hi` in the output extents and `pad_lo` for the
tap position. An emitter that matches either variant must rename the field and use both in its extent arithmetic.

`ScalarExpr` is exhaustive, so every `match` on it gains two arms. `Aggregate(fields)` is a struct, optional or enum value
and `Field(value, i)` reads field `i`, through nested aggregates and through a `Select` of two aggregates.
`KernelFn::resolve_aggregates` rewrites a field to the expression it names, so the checker, the oracle and `unpopped-cpu-c`
see scalar expressions; an emitter calls it before reading statements (`Module::hoist_extern_pure` already does).
`KernelFn::group_value` reads a `LocalGroup` as such a value. New `TypeError::AggregateValue` refuses a bare aggregate, a
field past the end or of a non-aggregate, and an aggregate in a position the rewrite does not cover (it covers a `Let`,
`Assign`, `Store` or `MaskedStore` value, an `If` condition and by-value call arguments). Only the field read is typed and
evaluated. There is no aggregate local, whole-aggregate assignment or memory layout: an aggregate is held as a group and is
stored or loaded field by field.

---

## `0.84.1` — refactor: smaller C-family walker functions (U39)

Eight functions in `unpopped-convert` are now under 50 code lines. No behaviour change.

---

## `0.84.0` — **BREAKING**: `Stmt::Sleep`, a timed pause

`Stmt` is exhaustive and gains `Sleep { nanos }` (`__nanosleep`; ROADMAP U48(b)). `check_kernel` takes an unsigned integer
duration. The oracle evaluates it and does not wait; `unpopped-cpu-c` emits nothing.

---

## `0.83.0` — **BREAKING**: `unpopped-convert` reduce and scan recognisers require a loop over consecutive elements from one end

`lift_scan` and `lift_reduction` now require a `for` whose update moves the loop variable by exactly one and that starts at an end of the range: an ascending loop at `0`, a descending loop at `<name> - 1` running down to `0` (`i >= 0` or `0 <= i`). Other loops, `while` included, decline, and so does a reduction whose loop starts at 1 after seeding from `in[0]`. The upper bound of an ascending loop is not checked. Tests: `reduce_scan_loop_steps.rs`.

---

## `0.82.0` — **BREAKING**: `Stmt::MatVec` and `Stmt::OuterAccumulate`

Two new statements: a per-thread matrix-vector product with an optional bias, and an atomic outer-product accumulate,
over `F32` runs of consecutive elements. The checker and the CPU oracle implement them; `unpopped-cpu-c` refuses them by
name and no emitter lowers them. Covers part of Slang union row 27. `Stmt` is exhaustive, so a consumer that matches it
needs two new arms.

`GroupKind::Nested { fields }` lets a local group's field be a struct, an optional, an enum or another nested struct
(`GroupField`, `InnerGroup`). The group's locals stay the flat leaf locals, so `CallArg::Group` is unchanged.
`check_kernel` checks each inner shape on its own locals, requires the fields to cover the locals exactly and bounds the
depth at 16. Covers part of Slang union row 36; an aggregate chosen by a condition and aggregates in memory are not
covered. Additive: `GroupKind` is `non_exhaustive`.

A new statement: a nearest or linear read of an `F32` `Read` buffer of rank 1 or 2 at `F32` coordinates, clamped or
wrapped. The checker and the CPU oracle implement it; `unpopped-cpu-c` refuses it by name. Covers part of Slang union
row 8. `Stmt` is exhaustive, so a consumer that matches it needs a new arm.

---

## `0.81.5` — tools: the local gate exits 1 on a red leg

`tools/gate.sh` now exits 1, naming the legs, when a leg is red; it exited 0 before. No crate source changed.

---

## `0.81.4` — converter: `for` initializer lowering

Updated lowering of a `for` initializer in the constant and general loop forms (ROADMAP U77).

---

## `0.81.3` — converter: local array sizes from constant locals

Updated typing of `const` locals in a local array's size expression (ROADMAP U77).

Updated oracle evaluation of constant integer expressions in float kernels, and converter typing of signed literals and enumerator initialisers (ROADMAP U77).

Updated the converter's reading of struct array field sizes, `memcpy` byte counts, `#pragma unroll` counts and tile widths written with a leading `0` (ROADMAP U77).

---

## `0.81.2` — `ScheduleHint::Loop` carries per-loop compiler attributes

`ScheduleHint::Loop { stages, flatten, disallow_acc_multi_buffer, disable_licm }` states attributes of the innermost
enclosing loop. It changes no result: the oracle and `unpopped-cpu-c` ignore it. `check_kernel` refuses it outside a loop
or with 0 stages. Covers part of Triton union row 43 (`warp_specialize` is not carried). Additive: `ScheduleHint` is
`non_exhaustive`.

---

## `0.81.1` — union idiom kernels (CUTLASS 61 and 81, Mojo 52 and 55)

Test-only; no library code changed. `tests/kernel_pdl_matmul_chain.rs`: two matrix multiplies as dependent launches
(`GridDepWait`; without it the oracle reports the race). `tests/kernel_int2_unpack.rs`: 2-bit signed weights unpacked from
a `U8` buffer by integer arithmetic and multiplied with `I8` activations. There is still no 2-bit element type: it has no
KISS dtype token. `tests/kernel_simd_wide_masked.rs`: a 256-bit value as two packed locals, divide and square root per
lane, and masked and strided access one lane at a time. There is still no single vector node for a width above 128 bits,
for those operators, or for a masked or strided vector access.

---

## `0.81.0` — **BREAKING**: `Stmt::Trap` and `Stmt::Print` (ROADMAP U48 c, d)

`Stmt::Trap` ends the launch in failure; the oracle returns `KernelTrap::DeviceTrap` and `unpopped-cpu-c` returns status `3`.
`Stmt::Print { parts }` takes literal text and scalar values; `oracle::capture_prints` collects the values (not formatted
text) for any `run_*` call. `unpopped-cpu-c` refuses `Print`. `KernelEffects` gains `traps` and `prints`. Covers Slang
union rows 45 (the `printf` and abort parts) and 61, and Triton row 67. Breaking: `Stmt` is exhaustive.

---

## `0.80.2` — an NVFP4 block-scaled GEMM kernel test

`tests/kernel_mx_gemm.rs` also runs the NVFP4 form (ROADMAP U47): `F4E2M1` operands, one `F8UE4M3` scale per 16 elements,
compared with a separately written host reference, with a NaN scale code and three mutants that fail by value.

Updated handling of counted-loop bounds and steps, and of reference parameters (ROADMAP U77). A `T&` parameter given a
scalar local whose address is taken now lifts.

Updated handling of struct and vector members in counted-loop bounds and steps, and of macro integer values (ROADMAP U77).

`Lowering::vector` is now offered lane-wise `Select` (scalar or per-lane condition), lane-wise `Cast` and `BitcastPacked`
(ROADMAP U80, #387). A seam that declines one still gets its
`Extract` lowered as scalar code. With no seam, a `Select` or `Cast` yielding a vector of a non-compute integer type now
declines rather than reaching the scalar `select`/`cast` seams. Tests check the operands and types each form is given.

---

## `0.80.1` — `block_layout`, std140 / std430 / scalar member offsets

`block_layout::{BlockType, member_offsets, derive_params}` derives block offsets under a `LayoutRule` for scalar,
vector, array and struct members (union row Slang 12). Additive. `tests/block_layout.rs` checks hand-worked offsets for
all three rules and the refusals.

`tests/kernel_append_consume.rs` runs `AppendStructuredBuffer` and `ConsumeStructuredBuffer` on the oracle as a buffer
plus a fetch-add counter (union row Slang 5). No library change.

`tests/kernel_union_math.rs` runs on the oracle: `saturate`, `lerp`, `modf` and `frexp` (Slang 40), and `modf`, `frexp`
and `sincos` as two results of one operand (Slang 41). No library change.

`Pack` now takes three scalar lanes, typed `Ty::Packed(elem, 3)` (Slang union row 35); it was refused with `BadLanes`.
`BitcastPacked` still refuses three lanes. An emitter that matches on a packed lane count can now see 3.
`tests/kernel_vector_idioms.rs` runs a three-lane sum, `dot`, `cross` and a 3x3 matrix product from existing nodes on
the oracle.

---

## `0.80.0` — **BREAKING**: `check_kernel` refuses `F8E8M0` as a compute type and in arithmetic

- `F8E8M0` is stored, copied, selected and cast from. Cast it before computing with it. Tests: `kernel_e8m0_storage.rs`.

- `Pack`, lane-wise `Add`/`Sub`/`Mul`/`Min`/`Max`/`Fma` and `Extract` reach `Lowering::vector` (`VectorOp`) when an emitter sets it; without it nothing changes except below. Test: `every_native_vector_form_reaches_the_seam_with_the_operands_the_oracle_uses`.
- Without the seam, lane-wise arithmetic on packed integer locals now declines instead of reaching the float `arith`/`binary`/`fma` seams.
- `Lowering::vector_type` names a vector type so a shared packed value is declared once; without it a shared packed value is inlined, no longer declared with the scalar compute type.

---

## `0.79.1` — `run_dependent_launch`, a two-launch oracle for `GridDepWait` (additive)

`oracle::kernel_pdl::run_dependent_launch` runs a prerequisite grid and then a dependent grid that shares some of its
buffers. A dependent thread's access that conflicts with one of the prerequisite grid is a `DataRace` unless the thread
executed `GridDepWait` first, or passed a barrier or acquired a release from a thread that had. Atomics of the two grids
at a scope that covers both need no wait. `run_launch` is unchanged. Tests: `tests/kernel_dependent_launch.rs`.

`tests/kernel_union_idioms.rs` runs on the oracle: two `F16` lanes packed into a `U32` (Slang 33), count-trailing-zeros
and bitfield extract and insert (Slang 38), a block view advanced as `Place` arithmetic in row and column order
(Triton 10), and uniform and Box-Muller normal floats from random words (Triton 39). No library change.

---

## `0.79.0` — **BREAKING**: `Stmt::WgmmaFence`, mixed and saturating `Wgmma`, `Tcgen05Mma::disable_output_lane`

`Stmt::WgmmaFence` (`wgmma.fence`, IR and oracle; serial C refuses). A `Stmt::Wgmma` now needs one before it and after any load or
store of its fragments, or the oracle traps `MissingWgmmaFence`. `Stmt::Wgmma` gains `b_ty` (mixed `s8`/`u8` and `e4m3`/`e5m2`
operands) and `satfinite`; `Stmt::Tcgen05Mma` gains `disable_output_lane`. Verified by oracle tests in
`kernel_wgmma.rs` and `kernel_tcgen05.rs` against references computed in the test.

---

## `0.78.3` — tests for Triton union row 24

No IR change. Row 24: the lifted row sort run through permuted views sorts an axis other than last, byte-equal to a hand
sort on every axis of a rank 3 tensor (`kernel_row_sort_other_axis.rs`).

`Bitcast` of a packed pair of `F4E2M1` to `U8` is admitted (lane 0 is the low nibble), so a kernel can store the pair as one
whole byte (`kernel_fp4_pair_store.rs`, all 256 pairs). The sub-byte `Store` refusal is unchanged. The kernel oracle also
evaluates a packed-to-integer `Bitcast` of other lane types, which it declined before as outside its integer subset.

---

## `0.78.2` — the interpreter runs an integer operator under a `Cast` or `Bitcast`

- The kernel interpreter no longer panics ("ill-typed Bitcast operand") on a checked kernel that puts an integer bitwise,
  shift or division operator directly under a `Cast`, `Bitcast` or `BitcastPacked`.

- `lower_expr` and `lower_dag` now spell an `Extract` of a `Pack`, or of `Add`, `Sub`, `Mul`,
  `Fma`, `Min`, `Max`, `Select` or `Cast` over packed values, or of a `BitcastPacked`, as scalar code for that lane
  (ROADMAP U80). These declined before. A whole packed value and a packed
  local still decline, as does an emitter that declares no compute dtype.
- New `unpopped::types::bitcast_lane`: the lane slicing moved from `unpopped-cpu-c` into the core.

---

## `0.78.1` — Added

`check_cast` admits `Cast` from `F8E8M0` to `f32`, `f32s` and `f64`. A conformance test pins that a written `Barrier` of `Warpgroup` scope is refused by name.

---

## `0.78.0` — **BREAKING**: wgmma int8 inputs and an f16 accumulator; `AccumSpec::Bf16x6`

`Stmt::Wgmma` accepts `I8`/`U8` inputs (one type for both) with a wrapping `I32` accumulator, and an `F16` accumulator for `F16` and 8-bit float inputs (K-major operands); the oracle runs both against references written in the tests. `AccumSpec::Bf16x6 { k_step }` splits each `F32` input into three bf16 parts and sums the six leading products. Breaking: kernels the checker refused before are now accepted, and `AccumSpec` has a new variant.
`TileMma` also takes 8-bit float (`E4M3`, `E5M2`) operand tiles into an `F32` accumulator.
`Stmt::Tcgen05Mma` takes `I8`/`U8` operands in any signedness pair (`.kind::i8`) into `I32` tensor memory, wrapping.

---

## `0.77.5` — Tests

Conformance kernels, each compared with an independent reference: a complex 3xTF32 GEMM, FP8 activations in the
mixed-input GEMM, an MX block-scaled GEMM with E8M0 scales, one kernel run under several cluster shapes, a vectorised GEMM under its alignment rule, and SIMD lane
shuffles and reductions.

Affected versions of the two layout fixes released in 0.77.4: both the `CopyAsync` fix and the `CopyBulk` / `CopyUnpack`
fix concern copies into an allocation that carries a layout, in 0.62.0 through 0.77.2. Both were reproduced at 0.62.0.

---

## `0.77.4` — Fixed

The kernel oracle now maps every element of a `CopyBulk` or `CopyUnpack` destination through the allocation layout. A copy into a laid-out `Shared` array that did not start at element 0 left the named elements unwritten.

The kernel oracle now maps every element of a `CopyAsync` destination through the allocation layout. Before, it mapped only the first element, wrote the rest contiguously and applied the layout again when the copy landed, so a valid copy into a laid-out `Shared` array trapped or put values in the wrong elements.

The kernel oracle evaluates a `Bitcast` or an integer `Cast` of an `F16` or other narrow float, including inside integer arithmetic, so a kernel packing two `F16` values into one `U32` runs.

Conformance kernels for random-word to float conversions, complex f64 GEMM, blockwise-scaled GEMM over Fp8E4M3FN operands, and GEMM epilogues (amax with FP8 output scale, layer normalisation, dropout), and a GEMM generated from a stated tile hierarchy and stage count, and an epilogue under a stated epilogue tiling in both store modes, and an NVFP4 GEMM chaining the block-scaled atom over two k steps, and a GEMM split over three devices, cooperative and ping-pong warp schedules, swizzled block rasterization, and an interpreter kernel.

---

## `0.77.3` — a block pointer and `advance` run as a C-recipe (Triton union row 10)

Test only: `kernel_c_recipes_triton.rs::triton_10_block_pointer_advance` runs a `tl.make_block_ptr` view with `tl.advance` as
`Place` index arithmetic and a loop-carried offset, with a hand-written reference and two mutants. No IR change.

An `AllocDecl` in `MemorySpace::Global` was refused; it is now scratch the program owns (Triton's `global_scratch_alloc`): one
instance per device for a launch, seen by every block, not initialized. `check_kernel` needs a launch for it
(`KernelError::AllocSpace` otherwise) and refuses a raw byte address or an atomic on it. The oracle race-checks it as global memory
and traps a read of an unwritten element (`KernelTrap::UninitializedScratch`, new). The C emitter declines it by name, as before.
Tests: `kernel_global_scratch.rs`.

---

## `0.77.2` — kernel effects analysis (U2b)

`unpopped::effects::{effects, module_effects}` return `KernelEffects`: storage read, written and accessed atomically, barrier and
collective scopes, other ordering, calls, launches and externs. `module_effects` also follows calls and launches, mapping callee
buffers through the arguments. A may-analysis: every branch counts and indices are not looked at. Additive. Not
`kernel::Effects`, which is what an extern declares. Tests: `crates/unpopped/tests/kernel_effects.rs`.

---

## `0.77.1` — C-family lifter reads leading-zero literals as octal

A leading-zero integer literal (`010`) was lifted as decimal, in kernel code, in `#define` bodies and in `#if`
conditions. It is now octal, as C reads it. The expression-only lifter declines it. A parenthesised `#define` body
with a `u` or `L` suffixed literal now declines where it is used in code: C computes it in the suffix's type, and
the lifted value did not (`(4294967295u + 1u)` was 4294967296).

---

## `0.77.0` — BREAKING: `ScalarExpr::ExternPure`, a pure extern call used as a value (U11)

`ScalarExpr` gains the variant `ExternPure { decl, ty, args }`, so every exhaustive match on it must add an arm. `check_module`,
the oracle's module runners and `unpopped-cpu-c`'s `lower_module` hoist it into a `Stmt::ExternCall` on a fresh local
(`Module::hoist_extern_pure`). v1 covers the value of a `Let`, `Assign`, `Store` or `MaskedStore` and an `If` condition; elsewhere,
and outside a module, it is refused.

The checker accepts a reference that returns one value per declared result (`result`, then `results`), and the oracle (both
evaluators) and `unpopped-cpu-c` pass every result back. Before, a reference for two or more results was refused. Tests: check, run,
and a compiled-C differential, launched and unlaunched.

---

## `0.76.1` — the fourth union re-score (coverage index 57% to 67%)

`docs/ir-union-rescore.md` and `docs/ir-union-evidence/rescore-2026-12-07/`. Docs only.

---

## `0.76.0` — **BREAKING**: the launch interpreter tests every kernel condition and vote predicate at its own type

A float condition (`If`, `While`, `Select`, masks, pointer `Select`, `Assume`) and a vote predicate are tested at their own type,
whatever the kernel compute type, so a branch can take a different arm than in earlier versions.
Tests: `crates/unpopped-cpu-c/tests/kernel_condition_types_emit_agrees.rs` (interpreter value and agreement with the emitted C).

---

## `0.75.10` — oracle row-sort index output is I32; newer serde_json

The plan oracle tagged and sized the index output of `SortOut::Both` with the value dtype while writing `I32`
positions into it. It is now an `I32` buffer of four bytes per element. `serde_json` is now at least 1.0.157.

Also unrecorded in the `0.75.9` entry: the walker lifts `enum` and `enum class`, and an atomic or `atomicCAS` through a
pointer into a buffer (a `Place::Raw` atomic, also in `check_kernel` and the oracle); the `f32` constants of
`__expf`, `__exp10f`, `__logf` and `__log10f` no longer decline in a `double` kernel.

---

## `0.75.9` — fix: add a class template or function template instance just before the kernel, not at the end of the text (U19)

The instance text the walker adds for `Trait<float>` or `helper<T>(..)` went at the END of the source. When an earlier region of a real `.cu` or `.cuh` (a trailing macro call with multi-line arguments, a host `<<<` launch) left the parser, the appended struct was swallowed: it was no struct, so `typename DT::Compute` found no trait and `log_cumsum_exp_backward_kernel` declined (`the type typename DT::Compute`) in census real mode, while the same kernel text lifted in guess mode. The text now goes immediately before the kernel, which the edits before it move. Tests: `tests/kernel_body_instances_survive_errors.rs` (fails without the change). Census (`docs/u19-census-tool`, real mode): 1898 of 2043 real instantiations lift, from 1845; kernels whose every instantiation lifts 358 to 371.

---

## `0.75.8` — docs, the versions affected by two defects fixed in 0.75.6

Two defects fixed in 0.75.6 (#628), with the versions each affected. (1) In `unpopped-cpu-c`, the C for a lane of a
`Pack` of narrow floats (`F16`/`Bf16`) computed on the bit patterns as integers, so a kernel with a packed local and
such a lane-wise operator stored integers (3 and 2 for 1.0 + 2.0 and 1.0 * 2.0) with status 0. Affected: 0.69.3
through 0.75.5; fixed in 0.75.6. Run at 12 git tags (0.68.3 and 0.69.1 refuse the kernel; 0.69.3 to 0.75.5 give the
wrong bytes; 0.75.6 and 0.75.7 agree with the expected values); versions with no tag were not run. (2) The launch
interpreter trapped `Unsupported` on an integer lane of a `BitcastPacked`: before 0.75.6. Run at v0.60.1, v0.66.14,
v0.66.16, v0.69.4, v0.75.5 (trap) and v0.75.6 (correct); below v0.60.1 it is read, not run.

`unpopped-cpu-c` declined a lane-wise operator (`Add`, `Mul`, ...) over a `BitcastPacked` value, and the oracle's
`Extract` of such an operator panicked `ill-typed Extract: NotPacked`. A `BitcastPacked` under a lane-wise operator now
reads as the `Pack` of its lanes, each sliced from the operand's bits (lane 0 least significant), in the oracle, the
launch interpreter and cpu-c. Lane types are as for a bare `BitcastPacked` (integers, `F32`, `F16`, `Bf16`, `I4`/`U4`).
Verified: the compiled C writes the interpreter's bytes for an `Add` and a `Mul` of two `BitcastPacked` values to `I8`x4,
`U16`x2 and `F32`x2 lanes, bound to a packed local, stored whole, and read one lane at a time.

`check_packed_bitcast` now takes `I4`/`U4` as a lane type (new `types::lane_bits`: 4 for the sub-byte integers,
otherwise `typed_bits`), so a 2-, 4-, 8- or 16-lane nibble view of an 8- to 64-bit word type-checks and the oracle
evaluates it (lane 0 the least significant nibble). `unpopped-cpu-c` spells a `BitcastPacked` to `I4`, `U4`, `F16` and
`Bf16` lanes, from an operand of 8 to 64 bits, and a `Bitcast` between a 16-bit integer and `F16`/`Bf16` (the pattern
itself). Verified: the compiled C writes the interpreter's bytes for every case; a lane-shift mutation turns both tests red.

A packed local of `I4` or `U4` lanes passed `check_kernel` but trapped `Unsupported` in the launch interpreter, and
`unpopped-cpu-c` declined it. Both now run it: a vector `Load` from a packed buffer (two elements to a byte, low nibble
first), a vector `Store` into and `Load` from a `Private` allocation, and a lane read through a widening `Cast`. The
checker is unchanged, so sub-byte lanes still take no `Pack` or arithmetic and no store outside `Private`. A
`BitcastPacked` to `I4`/`U4` lanes is still declined. Verified: the compiled C writes the interpreter's bytes for 2, 4, 8
and 16 lanes of both types.

`unpopped-cpu-c` declined a module function whose result local is packed (`local N is a packed function result`). It now
returns it through the same out-pointer as a scalar result, pointing to the array of lanes, copied whole at every
`Return` and into the caller's packed local, for `Call` and `CallTuple`, serial and in a launched module. Verified: the
compiled C writes the interpreter's bytes for a `Call` that returns 4 lanes, in a serial entry and with 2 threads; a
halved copy at the `Return` fails that test.

New CI job `windows-c` (`windows-latest`) runs `unpopped-cpu-c`'s `kernel_ptr_emit_agrees`, which compiles the emitted C
with the host compiler and compares it with the interpreter. The Linux jobs run it under the Linux compiler; this one uses
whatever `tests/support/cc.rs` finds on the Windows runner (including MSVC through vswhere). Under CI a missing compiler fails the test, so the leg cannot pass without compiling.
The same test passes locally on Windows (4 passed); the runner itself is unproven until this PR's CI runs. Branch protection must name the new check (PM).

---

## `0.75.7` — feat: lift a function template called without `<...>` when a pointer argument fixes its type (U19)

A `typename` parameter that a `T*` argument names is bound to that pointee (`float`, `double`, `int`, `unsigned int`). It declines when C++ would call an explicit specialisation or another function of the name, or when the body names the parameter in a template argument list. Census (`docs/u19-census-tool`): 1846 of 2043 real instantiations lift, from 1842; the `float` and `double` instantiations of `lp_pool1d_bw_kernel` and `lp_pool2d_bw_kernel` now lift. Tests: `tests/kernel_body_deduced_template.rs`.

A helper defined for more than one pointer type (`nonzero_atomic_inc(int32_t*)` and `(int64_t*)`) used to inline whichever definition came last. The walker now picks the overload whose pointer parameters have the pointee type of the argument given, prefers a plain function to a template of the same name, tells scalar overloads (`acc_fabs(float)`/`(double)`) apart by the exact argument type (an argument with side effects is not typed, and a call needing an arithmetic conversion finds none), and declines when none fits or when more than one does. Tests: `tests/kernel_body_overloads.rs`. Found by it: a name defined for several types used to inline its first definition for every call, so a `double` kernel could lift as the `float` overload (`lp_pool*_kernel`, `__powf`); those now pick the right overload, and census 1845 of 2043 real instantiations (from 1846) is that correction, see `docs/u19-census-tool`.

The C-family kernel-body walker reads `using namespace nvcuda;` inside a function as no statement (it declined `flash_decoding_split_kernel_tc`). Every other `using` directive or declaration still declines by name, since it can change name lookup. Tests: `tests/kernel_body_using_nvcuda.rs`.

---

## `0.75.6` — `unpopped-cpu-c` spells the two-lane `F16`/`Bf16` atomic `Add`, multicast included

`unpopped-cpu-c` now spells an `AtomicRmw` `Add` of a two-lane `F16` or `Bf16` value on a buffer or `Shared` pair, with
its old value, and its multicast form (ROADMAP U12b). Each lane is rounded once; a pair not aligned to two elements or
past the buffer returns the status the launch interpreter's trap maps to. Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`, `tests/kernel_multicast_emit_agrees.rs`.

`unpopped-cpu-c` now spells a `BitcastPacked` of a 32- or 64-bit scalar to integer or `F32` lanes, bound to a packed
local, stored, or read a lane at a time, lane 0 least significant (ROADMAP U15, slice 2). Narrow-float lanes and a
`BitcastPacked` under a lane-wise operator are still declined. Fixed: the launch interpreter trapped `Unsupported` on an
integer lane of a `BitcastPacked`. Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`.

`unpopped-cpu-c` now spells a packed local in a module function and in a launch with a `Device`, `Cluster` or `System`
barrier or several devices (ROADMAP U15, slice 2). A packed function result is declined by name. Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`.

`unpopped-cpu-c` now spells a packed local with `F16` or `Bf16` lanes: lane-wise arithmetic, `Extract`, and the vector
`Load`/`Store` (ROADMAP U15, slice 2). Sub-byte lanes are still declined. Two defects found building it are fixed:
the launch interpreter trapped `Unsupported` on a lane of a `Pack` whose lanes are not read at the compute dtype, and
the cpu-c C of such a lane of narrow floats computed on the bit patterns as integers. Not covered: a lane-wise operator
over two NaNs of different payloads (which one a C addition keeps is the compiler's choice). Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`, `tests/kernel_packed.rs`.

---

## `0.75.5` — fix: lift `(T)-x` with `T` a type alias; `isfinite`/`isinf` of an operand that is not the compute type (U19)

The C-family kernel-body walker reads `(Acc)-1` / `(Acc)+x` as the cast of the signed operand when `Acc` is a type and no variable has the name (the grammar hands it over as a subtraction; it declined by name). `isfinite` and `isinf` compare with a constant of the operand's type, so `isfinite((double)x)` in a `float` kernel lifts (it was a type mismatch). Census at this change (`docs/u19-census-tool/README.md`): 1842 of 2043 real instantiations lift (was 1838).

---

## `0.75.4` — padded ldmatrix forms recorded as blocked (docs only)

ROADMAP U8b and `docs/options-u8-copy-atoms.md`: `ldmatrix` `.b4x16_p64` and `.b6x16_p32` are marked blocked. The source side is stated (PTX ISA 9.5 5.5); where an element sits in the 8-bit result is not stated for `ldmatrix`, and there is no raw 6-bit `ElementKind`. Unblocks on a stated source or a measured run on hardware that executes these forms. No code change.

---

## `0.75.3` — feat: lift a memory read or `i++` in the right operand of `&&`/`||`

The C-family kernel-body walker lowers a right operand that reads memory or updates a local under an `If` on the left operand, so it runs only when C runs it (it declined before). Checked on the oracle, including an out-of-bounds read that a skipped operand must not perform.

`docs/u19-census-tool/README.md` records the census at `99ad854e` with its control `4ee1f411`: real mode 393 of 539 kernels (was 391), 1827 of 2043 real instantiations (was 1825).

---

## `0.75.2` — the C-family walker lifts the 1-bit `mma.sync` templates; `Stmt::Mma` takes a `B1` operand as `U32` words (U19)

`unpopped-convert` lifts `asm volatile("mma.sync.aligned.{m8n8k128,m16n8k128,m16n8k256}.row.col.s32.b1.b1.s32.{and,xor}.popc ...")` to `Stmt::Mma` with the shipped `B1` atoms; other `mma` templates still decline with their text. In `unpopped`, a `B1` `A` or `B` fragment may be held as `U32` words (the PTX `.b32` registers), word `r` holding elements `32r..32r+31`, low to high: an emitter that reads `Stmt::Mma` fragment allocations has to accept that element type for `B1` atoms. Verified on the oracle against a triple loop over the logical matrices.

`check_kernel` admits `F16` and `Bf16` values in `Stmt::Collective` for reduce, scan, shuffle, broadcast and the combine-function forms, and the oracle rounds each fold step to the value type. Vote and `MatchAny` refuse them, `CollectiveTuple` is unchanged, and `unpopped-cpu-c` declines a half collective by name. No barrier semantics change.

---

## `0.75.1` — `unpopped-convert` lifts `int* __shared__ p = s;` as a per-thread pointer (U19)

- **Changed (convert, U19):** `__shared__` after the `*` of an initialised pointer lifts, as a per-thread pointer; `nvcc` 13.3
  ignores the attribute there ("__declspec attributes ignored"). Oracle run in `kernel_body_shared_pointer`, matching the
  same kernel compiled by `nvcc` on an RTX 4070 (driver 621.47). Other `__shared__` pointer declarations still decline. Not run: HIP compilers.
- **Added (roadmap):** U78, a Windows CI leg for `kernel_ptr_emit_agrees`.

---

## `0.75.0` — **BREAKING**: a float `Select` in a kernel tests its condition at the condition's own type

A float Select condition is now tested at its own type, as If and integer Select are; earlier cpu-c versions rounded it
to the compute type first: run on the 30 non-yanked cpu-c versions with the smallest F64 subnormal; not run: yanked
versions, 0.32.1/0.34.3, F16/F32-in-half cases, other values than the smallest subnormal. No project of ours was found
that builds such a condition: a text search of 75 repositories, and a text read of how baracuda, fishstringer and vulkane
type a Select condition (each uses the plan's compute type); aliases and macros were not assessed. The launch interpreter
now tests it the same way.
Test: `tests/kernel_condition_types.rs`.

`check_kernel` now admits an `AtomicRmw` `Add` of a two-lane `F16` or `Bf16` value on a `Place::Multicast`, and the launch
interpreter adds each lane, rounded once, into the pair of every device's copy; the pair is aligned to two elements.
`unpopped-cpu-c` declines such a kernel: it does not compute on packed `F16`/`Bf16` locals. ROADMAP U12b. Test: `tests/kernel_atomic_half.rs`.

---

## `0.74.0` — **BREAKING**: the launch interpreter runs a `Select` on a non-integer condition; a wider-than-compute condition is not rounded away

`check_kernel` accepts a `Select` condition of any scalar type but `I4`/`U4`, and the launch interpreter trapped on a
non-integer one in an integer `Select`. It now tests the value `!= 0`. An `If`, `While` or mask over a condition wider than
the compute type (`F64`, or `F32` in an `F16`/`Bf16` kernel) was rounded to the compute type first, so a tiny nonzero value
was not taken; the interpreter now tests such a condition as it is, and its results change for such kernels. Run for the
`If` and the integer `Select` over the smallest `F64` in an `F32` kernel: `unpopped` 0.34.3 (the oldest with a launch
interpreter) and 0.73.1 did not take the `If` and trapped on the `Select`; the versions between were not measured. Other
condition paths are not yet covered; see ROADMAP U9f.
Test: `tests/kernel_condition_types.rs`.

---

## `0.73.1` — docs: which versions accepted an `F4E2M1`/`B1` `Store` outside `Private` (note to `0.73.0`)

Note to `0.73.0` (U9b).
`check_kernel` now refuses a `Store` of `F4E2M1` or `B1` outside `Private` memory. Versions 0.32.1 to 0.71.0 accepted it.
No published emitter we ran lowered such a store (`unpopped-cpu-c` every version, of which those up to 0.32.1 have no kernel
entry point; `baracuda-cuda-emit` the 16 that build with the probe; Slang, WGSL, SPIR-V, HLSL and GLSL latest only:
`fishstringer-slang-emit` 0.19.0, `unpopped-slang` 0.35.3, `vulkane-wgsl-emit`, `vulkane-spirv-emit`, `vulkane-hlsl-emit` and
`vulkane-glsl-emit` 0.40.0), so we measured no wrong or torn result. Not run: older versions of the Slang, WGSL, SPIR-V, HLSL
and GLSL emitters, `unpopped-harness`, scalar-parameter values, and emitters not on crates.io.

---

## `0.73.0` — **BREAKING**: a `Store` of an `F4E2M1` or `B1` element outside a `Private` allocation is refused (U9b)

The rule that refuses a sub-byte `Store` to shared or global memory (a read-modify-write of a byte two threads share) tested
only `I4`/`U4`, so `check_kernel` accepted the same store of `F4E2M1` and `B1`. All four are now refused with the same
`KernelError::TypeMismatch`; `Private` allocations are unchanged. Test: `tests/kernel_subbyte_global_store.rs`.

---

## `0.72.0` — **BREAKING**: `ConstInt` literals carry an `i128`, so every `U64` value is a literal (U1)

`ScalarExpr::ConstInt` and `DagNode::ConstInt` hold an `i128`; `ir::konst_int`, `types::check_int_leaf` and the
`Lowering::const_int` seam take one. A `U64` literal may be any value up to `u64::MAX`; a value outside its type's range is
still refused. `unpopped-cpu-c` spells a literal above `i64::MAX` with the `ULL` suffix. An emitter's `const_int` closure
changes its parameter type from `i64` to `i128`.
`unpopped-convert` lifts integer literals up to `u64::MAX` (hex, and decimal with a `u`/`ull` suffix) as `U64`; an unsuffixed or
signed decimal above `i64::MAX` still declines.

---

## `0.71.5` — **feat**: `ldmatrix` `.s8.s4` through `Stmt::MatrixLoad` (U8b)

- **Added:** a `MatrixLoad` from a `Shared` `I4` place is `ldmatrix.m8n16.s8.s4` (`count` 1, 2 or 4; no `trans`): the
  fragment is `4 * count` `I8` elements per lane, sign-extended. Oracle and serial C. No type changes. Not run on hardware.
- Not built: the `.b4x16_p64` and `.b6x16_p32` forms.

---

## `0.71.4` — **feat**: 8-bit forms of `Stmt::MatrixLoad` and `Stmt::MatrixStore` (U8b)

- **Added:** with 8-bit elements `MatrixLoad` is `ldmatrix.m16n16.trans.b8` (`count` 1 or 2) and `MatrixStore` is
  `stmatrix.m16n8.trans.b8` (`count` 1, 2 or 4); `trans` is required. Oracle and serial C. No type changes; kernels with
  16-bit elements are unaffected. The expanded 4-bit and 6-bit forms are not built.

---

## `0.71.3` — **feat**: 8-bit float and `tf32` inputs for `Stmt::Wgmma`; `tf32` for `Stmt::Tcgen05Mma`

- **Added:** `Wgmma { ab: Fp8E4M3FN | Fp8E5M2 }` (PTX `wgmma.mma_async.m64nNk32`, `A` and `B` of one type, `f32`
  accumulator): `K` is 32, shared-memory or register `A` (a 16-value fragment), no MN-major layout. Oracle only; serial C
  still refuses `Wgmma`. Mixed `e4m3`/`e5m2` operands and the `f16` accumulator are not expressible on this statement.
- **Added:** `ab: F32` means `.tf32` on both statements (`K` = 8 per instruction), each operand element rounded to tf32
  (ties away from zero) before its product, `f32` accumulator. No MN-major layout on `Wgmma`. Oracle only; serial C
  still refuses both.

---

## `0.71.2` — `F8UE4M3` is admitted as a stored kernel element (U47)

`check_kernel` accepts `F8UE4M3` (the NVFP4 scale) as a buffer, scalar parameter, local or allocation element; a value of
it is read and written through a `Cast`. It is still declined as the compute type (`DtypeNotComputed`), and `F8E3M4` is
still declined everywhere.

Of the block-scaled `mma.sync` atoms this makes one runnable, `mxf4nvf4` with `ue4m3` scales per 16; the `ue8m0`-scaled `mxf4nvf4` and `mxf8f6f4` atoms already ran (`tests/mma_atoms_blockscaled_run.rs` runs all of them).

`check_kernel` and the launch interpreter take a `Stmt::AtomicRmw` `Exchange` and a `Stmt::AtomicCas` on an `I128` or
`U128` buffer or `Shared` element (CUDA 128-bit `atomicExch`/`atomicCAS`): all 128 bits are compared and moved. The
arithmetic and bitwise ops, `I256`/`U256` and the multicast place are refused.

---

## `0.71.1` — docs: review records

Documentation only; no code change.

## `0.71.0` — **BREAKING**: `unpopped-convert` raises `rust-version` to 1.90; it declares the Rust version it builds with and CI builds it there

- **Breaking (convert):** `unpopped-convert` raises `rust-version` from 1.85 to 1.90. It never built on 1.85, and did not build below 1.91. It now builds on 1.90, which its `tree-sitter` dependency needs; the other crates stay at 1.85. CI's MSRV job did not build this crate; it does now.

- **Added (docs):** `docs/converter-behaviour-fixed.md`, linked from the `unpopped-convert` README: converter behaviour that
  changed after release, with first affected and fixed-in versions.

- **Changed (convert):** a counted `for` whose bound or step reads memory lifts as a `while` that reads it again on each
  iteration. Oracle runs in `kernel_body_loop_bound_memory`.

- **Added (convert, U19):** a mutable reference parameter of an inlined function binds to a memory element: reads and writes are
  loads and stores at the index the call saw. Oracle runs in `kernel_body_mutable_ref_element`.

- **Changed (convert, U77):** constant arithmetic wraps at its type's width; constant loops evaluate their condition and update in
  C's types; a counted loop compares as signed only when its start is known to be non-negative. Oracle runs in
  `kernel_body_constant_types`.
- **Changed (convert):** a `__shared__` pointer declaration declines by name (`kernel_body_shared_pointer`).

---

## `0.70.2` — `unpopped-cpu-c`: `CopyAsync` copies packed 4-bit elements one per destination element

`CopyAsync` from a packed 4-bit buffer: the emitted C copied one packed byte per element, giving wrong values (measured at 0.45.12, 0.60.20 and 0.69.3); by
reading the code it also read past the end of the source buffer (not run). Fixed.

`CopyAsync` from an `I4` or `U4` buffer now unpacks one element for each destination element, as `Load` does, so the
emitted C writes what the launch interpreter writes. Odd first elements and a `valid` count are covered. Verified by
`tests/kernel_async_copy_emit_agrees.rs` (compiled C against `run_launch`).

---

## `0.70.1` — Added

`unpopped-cpu-c` lowers pointer locals, `SetPtr` and `Place::Ptr` to native `T*` (ROADMAP U9c slice 4), checked against the interpreter. It carries no base id and does not bounds-check a dereference.

---

## `0.70.0` — **BREAKING**: pointer locals, `Stmt::SetPtr` and `Place::Ptr` in the IR, checker and interpreter (U9c)

- `LocalDecl::pointer(elem, space)`, `Stmt::SetPtr` with `PtrExpr::{Base, Offset, Select}` over `PtrBase::{Buffer, Alloc}`, and
  `Place::Ptr { local, offset }` for `Load`, `Store`, `MaskedLoad` and `MaskedStore` (`docs/design-u9c-place-ptr.md`).
  No `ScalarExpr` is added: a pointer is never a value, and the space is written, never inferred. A store through a local that can
  be set to a read-only base is refused. The interpreter runs it; every emitter declines it. `Stmt` gains a variant and
  `LocalDecl` a field. Tests: `crates/unpopped/tests/kernel_ptr.rs`.

---

## `0.69.3` — two-lane `F16`/`Bf16` atomic `Add` (U12b); a vector access of a laid-out allocation traps

A `Stmt::AtomicRmw` `Add` takes a two-lane packed value of `F16` or `Bf16` (PTX `atom.add.f16x2`, `.bf16x2`) on a buffer
element or a `Shared` allocation element: the place names the first of the pair, which must be at an even index
(`UnalignedVectorAccess` otherwise), each lane is added and rounded on its own, and `old` is the pair held before. Other
ops, the multicast place and `unpopped-cpu-c` do not take the pair (the checker or the emitter refuses).
In the launch interpreter a vector access of a laid-out allocation traps `Unsupported`.

`unpopped-cpu-c` spells a packed local as a small C array and a vector `Load` or `Store` as one `memcpy` of `lanes`
consecutive elements, in serial and launched kernels (ROADMAP U15). An unaligned vector access returns status `4`; one
past the allocation, or past the reach of a buffer's view (the C ABI carries no storage length), returns `1`. It declines
by name narrow-float and sub-byte lanes, `BitcastPacked`, packed locals in a module or in a launch with `Device`
barriers, peer places or several devices, and vector accesses of laid-out allocations. The launch interpreter now
evaluates a lane-wise operator over packed **locals**.
`unpopped::types::map_children` is public. Verified against the interpreter by compiling and running the C
(`tests/kernel_packed_emit_agrees.rs`).

---

## `0.69.2` — docs: review records

Documentation only; no code change.

## `0.69.1` — docs: review records

Documentation only; no code change.

## `0.69.0` — **BREAKING**: `unpopped-cpu-c` lowers a struct parameter, flattened to one C argument per field (U23)

- `unpopped-cpu-c` lowers `ParamKind::Struct` and `CallArg::Struct` instead of refusing them. The C signature takes one scalar
  argument per field, in declaration order, in the struct's position (`p<param>_<field>`); `KernelInterface` still lists the
  struct parameter and sets no `params_block`. Grid sources, dynamic extents and `dyn_layout` dimensions read the field.
  A caller that relied on the typed decline now gets code. Checked against the interpreter, with a value-failing mutant
  (ROADMAP U23). No thread-set, memory-kind or copy-count annotation.

---

## `0.68.4` — tests: pointer-array GEMM over `Place::Raw` and a tree-epilogue GEMM conformance kernel (U9, U9c)

- Test: a pointer-array (batched) GEMM over `Place::Raw` byte offsets (shuffled, gapped, shared operand), and a GEMM with a
  tree-shaped epilogue (two broadcasts, a shared node with two roots, two reductions), each against a host reference with
  value-failing mutants (ROADMAP U9, U9c).

---

## `0.68.3` — docs: review records

Documentation only; no code change.

## `0.68.2` — **feat**: the walker lifts chained assignment and `return f(...);` in a `void` function

- **Added (convert, U19):** `a = b = e;` with a named inner target lifts: the inner assignment first, then the outer one reads its
  converted value. Oracle runs in `kernel_body_chained_assignment`.
- **Added (convert, U19):** `return f(...);` in a `void` function runs the call, then returns. Oracle runs in
  `kernel_body_return_void_call`.

---

## `0.68.1` — **fix**: the accuracy bound of `approx` `Cos` is corrected

`numerics::COS_APPROX_ABS` is 2^-21.19 (it was 2^-21.41). For `__cosf` the CUDA Programming Guide lists 2^-21.41 (v13.5) and
2^-21.19 (v10.2 and earlier); the larger is used.

`lift_kernel_in` lifts a `for` with no initializer over a variable declared before it (the grid-stride shape
`for (; i < n; i += stride)`), and a non-counted `for` whose body holds its own `continue`: the update then leads every pass
after the first, so a `continue` runs it. Both were typed declines. Checked by oracle runs in `kernel_body_general_for`.

`int a = v < 2.5f ? n : 0;` stopped in the reference evaluator with `Unsupported("comparison of a non-integer operand")`: a
comparison inside an integer expression read both operands as integers. Float operands now compare as floats. Found while
testing the general `for`; regression test in `kernel_body_general_for`.

- **Changed (convert):** `__shared__` arrays and scalars lift as block-shared storage wherever `__shared__` stands among the
  specifiers; `__shared__` vectors, structs and `auto` decline by name.
- **Added (convert, U19):** `__shared__ T x;` scalars lift as one-element `Shared` allocations (load, store, compound
  assignment, integer `++`/`--` statements, atomics through `&x`).

A constant that passes through an integer cast now has the cast's width when the walker evaluates it, as at run time. The unary
`~` on integers lifts, in C's promoted type (it was a typed decline). Checked by oracle runs in `kernel_body_complement`.

---

## `0.68.0` — **BREAKING**: `QualOp::Cos`; the walker lifts `__cosf`

The kernel-body walker binds a `const T&` parameter of an inlined function to the memory element (`a[i]`, `*p`, a vector
read through a pointer) or struct member it is given: every read of the name sees the current value, and the index is the
one evaluated at the call, as C++ does (ROADMAP U19). Verified by oracle runs in `kernel_body_const_ref_element.rs`.

`QualOp` (exhaustive) gains `Cos` and `ApproxSpelling` gains `Cosf`: the kernel-body walker lifts `__cosf(x)` as an `approx`
`Qualified` cosine (ROADMAP U37). The bound is `numerics::COS_APPROX_ABS`, absolute, for an operand in `[-pi, pi]`: the CUDA
Programming Guide lists 2^-21.41 (v13.5) and 2^-21.19 (v10.2 and earlier); the larger is used (corrected after 0.68.0,
which shipped the smaller). Outside that interval nothing is promised. `unpopped-cpu-c` declines a `Qualified(Cos, ..)` by name. A match on `QualOp` needs the new arm.

---

## `0.67.11` — `std::size_t` and friends lift; comparisons are C `int` in lifted kernels

The kernel-body walker reads `std::size_t`, `std::int8_t`, `std::int32_t` and the other `std::`/`::` `<cstdint>` names, plus
`unsigned long long int` and `signed long long [int]` (ROADMAP U19, census).

A comparison, `&&`, `||` or `!` used as a value is typed as C `int`: it is a `Cast` of the 0/1 to `I32`. A value that is only
tested is unchanged.

Oracle: integer comparisons stored at a float type, and float-to-integer casts inside integer arithmetic, evaluate with integer
semantics.

---

## `0.67.10` — the walker lifts `__powf` and `NAN`

`__powf(x, y)` lifts as the approximate `Exp2` over `y * Log2(x)` (CUDA defines it as `__exp2f(y * __log2f(x))`, so a negative base is NaN), with no fast-math spelling recorded; C's `NAN` lifts as `CUDART_NAN` does, at F32 or F64 compute. Tested on the reference oracle, not on a device.

---

## `0.67.9` — caller-stated struct layouts in the CUDA kernel-body lifter (U38d, additive)

`LiftContext::with_struct_layout(name, StructLayout)` states a C struct's `sizeof` and field offsets, as the caller's compiler
reports them; the lifter derives no layout and checks the one given is self-consistent. With it, a `const void*` cast to a pointer
to that struct reads scalar, array and vector-typed fields as byte-offset loads. A write to a buffer read this way, a layout over a
local or shared array, and a struct read whole decline by name.

---

## `0.67.8` — `check_kernel` accepts a warp number offset by a subgroup-uniform multiple of the subgroup size

`(blockIdx.x * blockDim.x + tid) / N` and the `>> log2(N)` form, with `N` the one subgroup size the launch states, are now read as the same for every lane of a subgroup. Before, a `return` on such a value refused a later subgroup collective (`CollectiveAfterReturn`), and a collective under it was `BarrierDivergent`. The offset must be subgroup-uniform and, by its form, a multiple of `N`; the division form also needs an unsigned thread index. **More kernels are admitted; none that was admitted is now refused.** Verified: `kernel_warp_uniform` (accepted forms and three refused ones, each guard checked by removing it). Decline census over Baracuda `5611265f0`, same tool and flags before and after: guess mode 317 to 320 of 539 kernels (the three `CollectiveAfterReturn` declines of `stream_ops.cuh`); real mode unchanged.

---

## `0.67.7` — vector parameters of inlined helpers lift; `const T&` of a local binds that local (U19)

In `unpopped_convert::lift_kernel*`, a `const T&` parameter of an inlined helper binds the caller's local when the argument is a plain local of `T`; any other argument binds a temporary (a `const T&` of a memory element holds the value at the call).

A vector parameter of an inlined helper (`float2 v`, `float2& v`, `const float2& v`, through typedefs such as `dfloat2`) now lifts; it declined as "the type `float2`" (`tests/kernel_body_helper_vector_args.rs`, launch oracle).

`float4 v;` (also `float2`, `int4`, `uint2`, `half2` and the other vector types the walker takes) now lifts in `unpopped_convert::lift_kernel*`, every lane starting at zero, as an uninitialised scalar and struct field already do (C leaves it indeterminate; reading a lane before writing it is undefined there). It was declined unless the address of the vector was taken. Tested on the launch oracle (`tests/kernel_body_uninit_vectors.rs`: lane writes, untouched lanes, redeclaration in a loop body, integer and half vectors).

---

## `0.67.6` — the oracle traps a store to a bulk copy's global source while the copy is in flight (ROADMAP U51)

A global element a `CopyBulk` or `CopyUnpack` reads is in flight until a thread of the issuing block completes an `MbarWait` covering the copy; a generic `Store` to it before that is the new `KernelTrap::WriteToInFlightAsyncReadGlobal` (additive: `KernelTrap` is non-exhaustive). **Behaviour change:** such a kernel ran before. No copied byte moves. A raw source is not marked, an atomic writer is not checked.

---

## `0.67.5` — the walker lifts the double rounding intrinsics (U43b)

The walker lifts `__dadd_*`, `__dsub_*`, `__dmul_*`, `__ddiv_*`, `__dsqrt_*` and `__fma_*` at f64 (ROADMAP U43b, the lift half).

`check_kernel` and the oracle take `Add`, `Sub`, `Mul`, `Div`, `Fma` and `Sqrt` under a rounding mode at F16 and BF16 (`numerics_f64::eval_qualified_half`), which were refused before. `ftz` and `approx` stay refused, and cpu_c declines them by name. A plan now admits a rounding mode at F64, F16 and BF16 compute (it refused every qualifier outside f32/f32s); a half `Fma` stays out of a plan.

---

## `0.67.4` — fix: the reference oracle evaluates a qualified operation at its operand type

The reference oracle now evaluates a `Qualified` operation at its operand type.

Before 0.67.4 (from 0.64.0), a `Qualified` floating-point operation with a stated rounding mode inside a 64-bit kernel was
computed at 64 bits and then converted, so the stated rounding was lost (`1.0 + 2^-30` rounded up at 32 bits gave 1.0, not
1.0000001192092896); the oracle now rounds at the operand width. The in-repo cpu-c generator was not affected (other generators were not checked).

---

## `0.67.3` — `run_launch_scheduled`, a seeded resident-block scheduler for the launch oracle (U76)

`oracle::kernel_launch::run_launch_scheduled` keeps every block resident and may switch blocks after each atomic or fence, so a block can wait for a later block's write. A wait with no producer ends at `KernelTrap::NoProgress`. `run_launch` is unchanged. Tests in `kernel_atomic_order`.

---

## `0.67.2` — the review record ODP continuity follow-up (docs only)

Dated follow-up to batch 7: ODP lists no pending continuation in one family. Verdicts unchanged. Docs only.

---

## `0.67.1` — refactor: the last unpopped-convert files over 500 lines split, no behaviour change

The walker crate's `lib.rs` (1717 lines), `kernel_body/pointer.rs` and `kernel_body/inline.rs` are split into smaller modules: pure moves of functions and impl blocks, with no change to what any source lifts to. The no-grammar guard test now reads the test module from `src/tests.rs`. Verified by a byte-equal dump of the lift result over the corpus before and after, a multiset comparison of every function body, the workspace suite, clippy, fmt and doc (ROADMAP U39).

---

## `0.67.0` — **BREAKING**: `Stmt::LaunchGrid`, a device-side grid launch with no parent wait (U49)

A function that declares `max_depth` may be on a cycle of calls; every function on the cycle must declare one, the bounds on cycles sum to at most 64, and a call past a bound traps `KernelTrap::DepthExceeded`. A cycle without the bound, or through a `LaunchGrid`, stays `KernelError::CallCycle`. `unpopped-cpu-c` declines a function with a `max_depth` by name.

`Stmt` gains `LaunchGrid { callee, grid, block, stream, args }` and there is a new `LaunchStream` (`Null`, `FireAndForget`, `Tail`): CUDA dynamic parallelism (CDP2). There is no wait statement, as CDP2 has none (the NVIDIA sentences are quoted in `docs/design-device-launch-and-recursion.md`). `check_module` checks it, `run_launch_module` runs the launched grids after the parent grid (tail grids last), and `unpopped-cpu-c` declines it by name. Emitters for non-CUDA targets must decline it: see the patent note on the statement.

---

## `0.66.29` — additive: every `kind::f8f6f4` pairing and the `f16` accumulator for the fp8 atoms (ROADMAP U7 theme 3)

`MmaAtom::nvidia_m16n8k32_f8f6f4(a, b, acc)` takes any of e4m3, e5m2, e3m2, e2m3, e2m1 for A and for B with an `F16` or
`F32` accumulator; `MmaAtom::nvidia_m16n8k16_fp8(a, b, acc)` does the same for e4m3/e5m2 (PTX ISA 9.5 section
9.7.16.5.14). The placements are the ones already shipped (sections 9.7.16.5.9 and .10). Mixed `.dtype`/`.ctype` is not
expressible (one accumulator type per atom). Tests: `tests/mma_atoms_f8_pairs.rs`.

---

## `0.66.28` — additive: 1-bit `TileMma`, statement only; lowering held (ROADMAP U75)

`TileShape` gains `bit_op: Option<BitOp>`, made with `AllocDecl::b1_tile`: `B1` operand tiles whose `TileMma` combines
bits with `and` or `xor` and counts the set bits into an `S32` sum with `C`. Statement only; lowering is held:
no emitter spells it, there is no `Popc` statement and no per-field count. A `B1` tile cannot be stored. The tile patent text on `Stmt::TileLoad` applies.
Tests: `tests/kernel_tile_b1.rs`.

---

## `0.66.27` — additive: a tile can be flagged TF32 (ROADMAP U73)

`TileShape` (non-exhaustive) gains `tf32: bool`, made with `AllocDecl::tf32_tile(name, rows, cols)`: an `F32` tile whose
elements `TileMma` rounds to 10 mantissa bits, ties away from zero (the tf32 atoms' rule), before the products: the
`wmma` `f32.tf32.tf32.f32` form. A and B are both flagged or neither, C and D are plain `F32`. Not written to JSON when
false. `unpopped-cpu-c` still declines every tile statement. Tests: `tests/kernel_tile_tf32.rs`.

---

## `0.66.26` — additive: `TileMma` multiplies integer tiles into an `S32` accumulator (ROADMAP U74)

Tiles may now hold `I32`, `I8`, `U8`, `I4` or `U4` elements, and `Stmt::TileMma` takes `S8`/`U8`/`S4`/`U4` operands (A and
B the same type) with an `I32` C and D: exact integer sums that wrap at 32 bits, the integer `wmma.mma` types of PTX ISA 9.5
section 9.7.16.4.5. `.satfinite` is not modelled. A `TileStore` of a sub-byte tile is refused. The `why` texts of the
element-type and accumulator refusals changed.
`fixtures::fixtures_integer` now also returns `TileLoad`, `TileFill` and `TileStore` (not `TileMma`: it needs 8- or 4-bit
operands). `unpopped-cpu-c` still declines every tile statement. Tests:
`tests/kernel_tile_int.rs` (red before the change).

---

## `0.66.25` — additive: `TileMma` takes an `F16` or `BF16` accumulator (ROADMAP U72)

`Stmt::TileMma` now accumulates in `F16` or `BF16` when A and B are `F16`/`BF16` (the WMMA `.f16` accumulator, Apple's
`half` `simdgroup_matrix`): exact `f64` products, `C` plus the products in ascending `k`, one rounding to the accumulator
type, as `Stmt::Mma`'s half-width accumulator does. An `F32` or `F64` operand with a half accumulator stays refused; the
refusal's `why` text changed to name the third admitted form. Tests: `tests/kernel_tile_half_accum.rs` (red before the
change; its inputs separate one rounding from per-step and through-`f32` rounding) and four shapes in
`tests/kernel_tile_mma_shapes.rs`. `unpopped-cpu-c` still declines every tile statement.

---

## `0.66.24` — docs: review records

Documentation only; no code change.

## `0.66.23` — a 3-D convolution conformance kernel (CUTLASS row 46)

`crates/unpopped/tests/kernel_conv_3d.rs`: an NDHWC 3-D convolution with a different stride, dilation and asymmetric padding on
each spatial axis, checker-valid, run on the oracle and compared with a host scatter reference; three axis mutants fail by value.
The CUTLASS survey notes which of its theme 1 rows already have kernel-layer tests.

---

## `0.66.22` — docs: review records

Documentation only; no code change.

## `0.66.21` — added: the completion of a `wgmma` or `tcgen05` read is a logged read for the oracle's race detector (ROADMAP U51, the happens-before half)

**Additive; the oracle traps more.** The `WgmmaWait` that covers a `wgmma` (or the `Tcgen05Commit` that follows a `Tcgen05Mma`) now ends each tile read it covers **as a read by that thread at that point**, in addition to the read logged at issue. A generic write to that element that is **not ordered after the completion** is therefore a `KernelTrap::DataRace`, **even when nothing is in flight any more**: before this, such a write was caught only if it happened to run while the read was in flight (`WriteToInFlightAsyncRead`, #559 and #566) and was missed when the scheduler ran the completion first. PTX ISA 9.5: 9.7.17.4 and 9.7.18 ("The completion ... is followed by an implicit generic-async proxy fence", so a generic write is safe only when ordered after it); 8.7.1 (a conflict not related in causality order is a data race). A write ordered after the completion (a block barrier after the wait, or an `mbarrier` acquire on the commit's barrier) is legal, and **a read is never a conflict** with the completion read. **No new trap variant, no consumer arm, no `pub` item** (the existing `DataRace`); this is the oracle's own race bookkeeping, not a user-visible API. **Cost:** the retire step logs one read per element it retires, in the existing per-element log (no new storage). The in-flight trap of #559 and #566 is unchanged. Not here: an atomic as the writer, and the `CopyBulk`-source hazard (`docs/options-u51-deferred-bulk-read.md`: it needs a deferred-read model first).

---

## `0.66.20` — docs: review records

Documentation only; no code change.

## `0.66.19` — refactor: the C-family walker split into smaller files, no behaviour change

Six `unpopped-convert` source files over 500 lines (`kernel_body/context.rs`, `kernel_body.rs`, `calls.rs`, `templates.rs`, `structs.rs`, `statements.rs`, and the vector part of `declarations.rs`) are split into smaller modules: pure moves of functions and impl blocks, one file per commit, with no change to what any source lifts to. Verified by a byte-equal dump of the lift result over the corpus before and after, a multiset comparison of every function body (one hand-reviewed path edit), the workspace suite, clippy and fmt (ROADMAP U39).

---

## `0.66.18` — refactor: the C-family walker methods split under 50 lines, no behaviour change

The C-family lift walker (`unpopped-convert`) had 17 methods over 50 lines and one over 8 parameters. Each is split into smaller helpers, one commit per method, with no change to what any source lifts to. Verified by a dump of the lift result over the 685-kernel corpus that is byte-equal before and after, a mutant pass over the split dispatch and early-return paths, the workspace suite, clippy and fmt (ROADMAP U39).

---

## `0.66.17` — added: a generic `Store` to a tile a `Tcgen05Mma` still reads traps `WriteToInFlightAsyncRead` until its `Tcgen05Commit` (ROADMAP U51)

**Additive; the oracle traps more.** After a `Tcgen05Mma` has read a `Shared` element of its A or B tile (a `Tcgen05Mma` of a 4-bit tile too) and before the `Tcgen05Commit` of the thread that issued it, a generic-proxy `Store` to that element by any thread is `KernelTrap::WriteToInFlightAsyncRead { alloc }` (the variant 0.66.11 added for `Wgmma`, `non_exhaustive`). PTX ISA 9.5, 9.7.18: `tcgen05.commit` makes the mbarrier track the completion of the prior asynchronous operations, and a generic write to an operand before that completion conflicts with the mma's read (8.7.1; the proxies are not morally strong to each other, 8.7). The oracle completes an mma at its commit's arrive; an mma that is **never committed** keeps its tiles in flight, so a later store traps. This is the `tcgen05` half of the in-flight hazard #559 gave `Wgmma` (and #561 fixed for `tcgen05`, where the 0.66.11 mark had leaked). **Modelled: the schedule-dependent half only**; not modelled: an atomic as the writer, a `CopyBulk` source read in flight, and a write unordered with the completion that runs after it. **No consumer arm changes** (oracle only; the trap variant exists). **Cost:** one `u32` counter in the existing per-element log (its `Access` is 120 bytes before and after, #559) and one 16-byte entry per element a thread's `Tcgen05Mma` reads until its commit (a 128 x 16 `bf16` tile is 2048 entries, 32 KB, on the issuing thread).

---

## `0.66.16` — added: packed locals and vector accesses in a kernel: `Let`/`Assign`/`Extract` of a packed local, a vector `Load` and `Store` (ROADMAP U15, slice 1)

**Additive; the oracle and the checker accept more.** A local declared `LocalDecl::packed(elem, lanes)` (8 lanes of at most 16 bits or 16 lanes of 8 bits, within 128 bits, the type rules of #380) now **runs**: the launch oracle holds it as one word of bits, lane 0 least significant (the layout `BitcastPacked` slices), so `Let` and `Assign` of a `Pack`, a lane-wise operator or a `BitcastPacked`, and `Extract(Local(p), i)`, evaluate; they trapped `Unsupported("packed value")` (the pinned gap `a_packed_local_is_a_pinned_gap`, flipped to `a_packed_local_reads_back_each_lane_as_written`). **A `Load` into a packed local is a vector load** of `lanes` consecutive elements from a buffer element or an allocation element, **one access**, and **a `Store` of a packed value is a vector store**; the first element of either must be a multiple of the lane count (`KernelTrap::UnalignedVectorAccess { lanes }`, a new variant of the `non_exhaustive` `KernelTrap`), the whole access must be in range (`OutOfBounds`), and a packed local's element type must be the buffer's (else the existing `TypeMismatch`). A vector access through any other place (a peer, a raw address, a multicast element, a tile) is refused by name. No new `Stmt`, `ScalarExpr` or `Ty`; `LocalDecl::packed` and `Ty::Packed` already existed. **No latency- or isomorphism-driven selection:** the program names what is packed and no pass chooses it. Not here: a `unpopped-cpu-c` spelling of a packed local (slice 2), a scalarize pass (not needed by this form), packed operands of arithmetic beyond `Extract`. **Consumers:** an emitter that lowers a kernel with a packed local or a vector access must spell it (CUDA `uint4`/`float4`) or decline by name; `unpopped-cpu-c` declines by name until slice 2.

---

## `0.66.15` — added: a sliced row-streamed `RowReduce` input, opt-in per backend (`Backend::strided_row_reduce`, ROADMAP E20)

**Additive; default off, so no existing backend sees a change.** A rank-2 `RowReduce` input whose last axis has stride 1 and whose row stride `ld` is not the row length `k` (`x[:, a:a+k]` of a wider matrix: structure-key class `InnerContig`) is admitted by the plan gate **only for a backend whose new `Backend::strided_row_reduce` returns `true`** (the trait method defaults to `false`, as `total_integer_ops` does; `IntegerOpsGate` gains `declares_strided_row_reduce`, also defaulted, which `Backend` implements). For every other backend the gate refuses it exactly as before (`PlanError::InadmissibleOpInCell`, "must be contiguous"). The oracle reads such an input as `row * ld + j` (`ld` is the descriptor's row stride) and reduces the same `k` elements in the same ascending order, so the result is **byte-equal to the dense result of the copied slice**; the dense path is unchanged. **Stays declined whatever the backend says:** a transposed streamed input (the reduced axis strided), a broadcast streamed input, a flipped one (the reduction order is part of the answer), and a sliced one above rank 2. No emitter in this repo lowers a plan `RowReduce` (`unpopped-cpu-c` does not), so nothing here changes an emitter; **a backend that opts in takes on reading the row stride** (baracuda's CUDA emitter is the only consumer: 8 files name `RowReduce` at its origin/main, fishstringer 1, the rest 0). The `Scan` and the other roles are not touched.

---

## `0.66.14` — docs: four design notes, the strided RowReduce/Scan operand (E20), the BlockSpmd lowering (U65), the wide packed values (U15) and bounded recursion (U49's separable half)

`docs/options-e20-strided-rowreduce.md`: what the plan gate and the oracle assume (a structure-key layout class, role-based flat indexes, `base = row * k`, a sequential ascending-`j` `f64` reduction), each layout separately (sliced: build, with the row stride; transposed and broadcast: decline by name; flipped: stays declined because the reduction order is part of the answer), the consumer count (baracuda 8 files, fishstringer 1, the rest 0; `PlanError` is `non_exhaustive`) and the smallest red-first slice (an opt-in `Backend` gate, default off, and the oracle reading `row * ld`). `docs/options-u65-block-spmd.md`: what `BlockSpmd` lowering is, what exists to lower to, three options (a declaration field; a separate `TileProgram` type with a lowering and a differential; lower in the consumer) and a recommendation: the declaration now, the lowering **only after the patent read**, which is routed and unread. Docs only; no code. `docs/options-u15-wide-packed-values.md`: what exists (the types, `Extract` of a `Pack`, the pinned packed-local gap), what an emitter actually needs (one vector access with an alignment rule), three options (a scalarize pass, native packed values with a vector `Load`/`Store`, decline) and a recommendation of the native form in two slices. `docs/design-bounded-recursion.md` (U49's separable half, option C of CireSnave board 530; the launch-and-wait statement stays HELD): a declared `max_depth` on every function of a call cycle, a `DepthExceeded` trap, and what each layer needs (`check_module` as a strongly-connected-components pass with a barrier-uniformity fixpoint, the oracle's per-function depth counter and a host-stack ceiling, cpu-c forward declarations and a depth guard, and the emitters that must decline a cyclic module by name). No code.

---

## `0.66.13` — fixed: a store to a tile after a `Tcgen05Mma` completed trapped `WriteToInFlightAsyncRead` (a regression of 0.66.11)

**0.66.11 trapped a legal `tcgen05` kernel; fixed here.** 0.66.11 (#559) made a generic `Store` to a `Shared` element a `Wgmma` still reads trap as `WriteToInFlightAsyncRead` until its `WgmmaWait`. A `Tcgen05Mma` reads its A and B tiles through the same function and so marked them in flight too, but it completes on an `mbarrier` that no `WgmmaWait` covers, so nothing ever retired the mark: **every later generic store to a `tcgen05` operand tile trapped, even after the mma had completed and its commit was waited on.** The mark is now taken for a `Wgmma` only. Found by the lane while checking the remaining U51 work (the in-flight hazard for `Tcgen05Mma`); the `tcgen05` suites did not store to a tile after the mma, so the gate did not see it. Regression test `a_store_to_a_tile_after_a_tcgen05_mma_has_completed_is_legal` (red on 0.66.11: `Err(WriteToInFlightAsyncRead { alloc: 0 })`). Oracle only; no consumer arm changes. The in-flight hazard for `Tcgen05Mma` itself is still unmodelled, as the 0.66.11 note says.

0.66.5 to 0.66.12 were not published separately (crates.io had 0.66.4 before this); 0.66.11, which carried the regression, never reached crates.io. Their changes ship in the one publish that carries this entry.

---

## `0.66.12` — changed: U39 slice B, 18 more walker methods in `unpopped-convert` brought under 50 code lines (no behaviour change)

Eighteen more methods of the kernel-body walker (`crates/unpopped-convert/src/kernel_body/`: calls, declarations, places, statements, structs, templates) are split so each is under 50 code lines, ROADMAP U39 slice B. No public item changes (0 `pub` lines in the diff) and no behaviour change; the lane pins this by a byte-equal lift-output comparison (697 results, sha256s in the PR body), 11 suite mutants and 2 pin-only mutants caught and 1 documented survivor (the lane's account). Fragment written by pm-assist from the lane's READY: the PR carried none.

---

## `0.66.11` — added: `KernelTrap::WriteToInFlightAsyncRead`: a generic `Store` to a `Shared` element a `wgmma` still reads (ROADMAP U51, the opposite hazard)

**Additive; the oracle traps more.** After a `Wgmma` has read a `Shared` element (A or B tile) and before the `WgmmaWait` that covers the group it was committed in, a generic-proxy `Store` to that element by any thread is `KernelTrap::WriteToInFlightAsyncRead { alloc }` (a new variant of the `non_exhaustive` `KernelTrap`). PTX ISA 9.5: "The completion of a wgmma.mma_async operation is followed by an implicit generic-async proxy fence" (9.7.17.4) and `wgmma.wait_group` waits for it (9.7.17.7.3), so a generic write after the wait is ordered and one before it conflicts with the in-flight async read (8.7.1; the proxies are not morally strong to each other, 8.7). A wait that leaves the group pending (`pending` of 1 with one group) retires nothing; an uncommitted operation stays in flight. **Modelled: the schedule-dependent half only** (a store that runs while the read is in flight); a store that is unordered with the completion but runs after it is not trapped here (the oracle's happens-before race detector catches the unordered one against the issue-time reads). Not modelled: an atomic as the writer, a `Tcgen05Mma` or `CopyBulk` source read in flight. **No consumer arm changes** (oracle only). **Cost, measured over the `unpopped`, `unpopped-conformance` and `unpopped-cpu-c` suites:** `Access` is 120 bytes before and after (the new `u32` counter fits its padding); the largest `Shared` log of a block is 14,338 elements (a map entry is 136 bytes: 1.9 MB, as before); the new per-thread state is one 16-byte entry per element a thread's `wgmma` operations read until their wait (at most 48 entries, 768 bytes, per operation per thread for `n` of 256).

---

## `0.66.10` — added: `Stmt::ProxyFence` over `Global`, the `.async.global` form, and `KernelTrap::MissingProxyFenceGlobal` (ROADMAP U51)

**Additive; the checker admits more, and the oracle traps more.** `check_kernel` now admits a `ProxyFence { space: Global }` (it admitted `Shared` only); the oracle gives it the meaning PTX ISA 9.5 gives `fence.proxy.async.global` (9.7.15.4; the proxy rule 8.7 "morally strong operations ... performed via the same proxy", the async proxy 9.7.10.28.2): a generic-proxy store to a global buffer, then an async-proxy read of that element (the source of a `CopyBulk` or `CopyUnpack`, a `cp.async.bulk`) with no `ProxyFence` over `Global` **by the thread that wrote it** in between is `KernelTrap::MissingProxyFenceGlobal { buffer }` (a new variant of the `non_exhaustive` `KernelTrap`), as `MissingProxyFence` is for `Shared`. A fence of another thread, a `Shared` fence, and a later write by another thread to the same element do not cover it; an element no thread wrote in the kernel is host data and needs none. **No consumer arm changes:** `Stmt::ProxyFence { space }` already carries the space, so this is an oracle and checker change only; an emitter that assumed `Shared` must spell `.async.global` for the new space or decline it by name. **Cost (measured over the `unpopped`, `unpopped-conformance` and `unpopped-cpu-c` suites at this head):** no new per-element storage in the race log (its `unfenced` field existed); the new state is one 16-byte entry per generically-written global element in the writer's own list until its fence, so a fence visits only that thread's writes, and the largest launch measured logs 66,568 global elements (`Access` 120 bytes, a map entry 136: 8.6 MiB, as before) with at most 648 unfenced entries in one thread (10 KB) and at most 1.0 MB across all threads; each generic global write does one extra map lookup. Not built and unchanged: the opposite hazard (an async read then a generic write) is the next slice; `.shared::cluster`, the uni-directional scoped forms, `.tensormap::generic` (**held**: no tensor-map object, by the patent conditions on record) and the fabric proxy are not touched.

---

## `0.66.9` — docs: the memory-model proxies reading (ROADMAP U51): what the PTX text says, what `ProxyFence` already is, what is open

`docs/options-u51-memory-proxies.md` records the PTX ISA 9.5 text on proxies (the four proxies, the morally-strong rule, the bi-directional and uni-directional `fence.proxy` forms, the implicit fence at an async operation's completion) and finds the ruling met by `Stmt::ProxyFence { space }` and the oracle's `MissingProxyFence` (Shared only; checked by `Wgmma` and `Tcgen05Mma`), not by a field on `Fence`. Open: `.async.global` and the opposite hazard (additive), the uni-directional scoped forms (breaking, only on demand), `.alias` (a no-op without an aliasing address model); held: `.tensormap::generic` (no tensor-map object) and the fabric proxy. The ROADMAP U51 row is corrected. Docs only.

---

## `0.66.8` — changed: U39 slice A, 17 walker methods in `unpopped-convert` brought under 50 code lines (no behaviour change)

Seventeen methods of the kernel-body walker (`crates/unpopped-convert/src/kernel_body*`: calls, complex, context, cpasync, declarations, inline, memcpy, switch, templates, unrolled) are split so each is under 50 code lines, ROADMAP U39 slice A. No public item changes (0 `pub` lines in the diff) and no behaviour change; the lane pins this by a byte-equal lift-output comparison (scripts under `.lane-state/u39-pin`, in the PR body) and 12 of 14 seeded mutants caught (the lane's account). Fragment written by pm-assist from the lane's READY: the PR carried none.

---

## `0.66.7` — added: the multimem bitwise ops and the 64-bit and F64 `red` (ROADMAP U24b)

**Additive in the type system; the checker admits more.** A `MulticastLoadReduce` and an `AtomicRmw` on a `Place::Multicast` now take `And`, `Or` and `Xor` on `I32`, `U32`, `I64` and `U64` (the ISA's `.and`/`.or`/`.xor` over `.b32`/`.b64`), and a `red` takes `Add`, `Min`, `Max` on `I64` and `U64` and `Add` on `F64` (PTX ISA 9.5, section 9.7.10.15: a float `.redop` is `.add` only, so a float `And`/`Or`/`Xor` stays refused, and no exchange, increment or decrement exists for either instruction; the refusal messages name these). The oracle already computed every one; the cpu-c serial C agrees with it (`kernel_multicast_emit_agrees.rs`) and a seeded mutant of the 64-bit `and` is caught; `tests/kernel_multicast_gaps.rs` checks every integer op on 32- and 64-bit elements against a host fold. **Consumers:** as for the first slice (U24), a kernel `check_kernel` refused now passes, so an emitter that assumed the refusal set must spell `.and`/`.or`/`.xor` (`.b32`/`.b64`) and the 64-bit `red` forms or decline them by name. Still open and additive: the FP8 packs, `.acc::f32`/`.acc::f16`, the `.vN` vector forms.

---

## `0.66.6` — added: the fixtures' second form (ROADMAP U62): `fixtures_simplest`, `fixtures_integer`, `fixtures_u64_compute` and `launch_needs`

**Additive, behind the `fixtures` feature.** The per-`Stmt` fixtures of U60 (`fixtures()`, unchanged) have a second form for an emitter whose test stopped before the statement arm. `fixtures_simplest()` gives every kernel fixture the smallest launch `check_kernel` admits (searched over one thread, a block of 32, a block of 128, each with and without a subgroup of 32; no cluster; the devices it already spans; only the allocations it declares): 43 of the 48 kernel fixtures take one block of one thread (the 13 kernel fixtures that had no launch, fishstringer's request, now have one), `Mma`, `MatrixLoad` and `MatrixStore` a warp, `Tcgen05Ld` a warp and `Wgmma` a warpgroup. **That is the checker's minimum, not an emitter's:** an emitter with its own launch rule (a warpgroup for `wgmma`) still needs the realistic shapes `fixtures()` keeps. `fixtures_integer()` lists the fixtures that have an **integer-typed** form (`I32` compute, buffer and locals, integer constants; 39 of the 48, vulkane's glsl/wgsl/hlsl refuse every `F32` fixture on its dtype), and not the float-by-nature ones (`Mma`, `MatrixLoad`, `Wgmma`, the tile statements). `fixtures_u64_compute()` lists `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `CopyUnpack` and `Tcgen05Commit` with a `U64` compute type (vulkane's spirv stops them at "not a static shared array of the compute dtype"). `launch_needs(name)` names the launch and allocation features each simplest fixture needs, computed from the fixture so it cannot drift; the four `Module` fixtures (`CollectiveTuple`, `Call`, `CallTuple`, `ExternCall`) say they have no `lower_kernel` entry. Every listed fixture passes the checker and contains its own variant (tests); the search is checked to be the smallest by refusing every earlier candidate; 6 seeded mutants caught. The answers behind it are the five emitter lanes' of 2026-11-26 (baracuda: 20 variants; vulkane: 13 and an integer or `U64` form; fishstringer: 15 without a launch; bonefish and rockfish: not affected).

---

## `0.66.5` — added: the multimem forms the PTX ISA has (ROADMAP U24): 64-bit and F64 `ld_reduce`, a `red` at `Relaxed` and at every `multimem` scope

**Additive in the type system; the checker admits more.** A `MulticastLoadReduce` now takes `Add`, `Min`, `Max` on `I64` and `U64` (`I64` `Add` is `.add.u64`) and `Add` on `F64`; an `AtomicRmw` on a `Place::Multicast` now takes `order: Relaxed` as well as `Release` and `scope: Block`, `Cluster` or `Device` as well as `System` (`.relaxed`/`.release`, `.cta`/`.cluster`/`.gpu`/`.sys`). Each was read against the PTX ISA 9.5, section 9.7.10.15 (`docs/options-u24-multimem-gaps.md`). **Stays refused, with the ISA reason in the `MulticastUnsupported` message:** `ld_reduce` `Min`/`Max` on `F32` or `F64` (no `.f32`/`.f64` in `.min`/`.max`), integers narrower than 32 bits, a `red` with an old value (no destination operand), a `red` at `Acquire`, `AcqRel` or `SeqCst` (`.redsem` is `.relaxed` or `.release`). The oracle already computed every admitted form; the cpu-c serial C agrees with it (`kernel_multicast_emit_agrees.rs`), with seeded mutants of the 64-bit spelling caught. **Consumers:** a kernel that `check_kernel` refused now passes, so an emitter that assumed the old refusal set must spell the new forms (`.s64`/`.u64`/`.f64`; `I64` `Add` as `.add.u64`) or decline them by name; a narrower `red` scope is a `DataRace` in the oracle when two devices reduce into the same element, as for any atomic. Gaps found and not built (`And`/`Or`/`Xor`, `red` on 64-bit, FP8 packs, `.acc`, and the missing scalar 16-bit form in the ISA) are in the note.

---

## `0.66.4` — docs: ROADMAP U52 row, A2 built (#549) and what an A1 demand would look like

The ROADMAP U52 row says shape A2 (local groups, #549) is built and what is still open: A1, typed aggregate expressions, which would be a breaking `ScalarExpr` batch (the 32-file chain counted in `docs/options-u52-aggregate-locals.md`), and the three things only A1 can say (a field of a field, an aggregate chosen by a condition, an aggregate stored to or loaded from memory), each refused by name today. A docs change; no source, no test.

---

## `0.66.3` — added: local groups, `KernelFn::groups`, `LocalGroup`, `GroupKind` and `CallArg::Group` (ROADMAP U52, shape A2)

**Additive.** A kernel names sets of its scalar locals that form one aggregate value: `KernelFn::groups: Vec<LocalGroup>` (`serde(default, skip_serializing_if)`, so a kernel without one keeps its text and its revision hash), each `LocalGroup { name, kind, locals }` with `GroupKind::{Struct { field_names }, Optional, Enum { variant_names }}`, built with `KernelFn::with_group`. The members are still ordinary scalar locals: no new `ScalarExpr`, `Stmt` or `Ty`, so nothing breaks (`KernelFn`, `LocalGroup`, `GroupKind`, `CallArg` and `KernelError` are `non_exhaustive`). `CallArg::Group(id)` passes a group to a callee's `ParamKind::Struct` parameter, each member becoming the matching field. `check_kernel` adds five rules, each refused by name with an accepted control in `tests/kernel_local_groups.rs`: **(1)** a local is in at most one group and every member is declared (`KernelError::LocalGroup`); **(2)** the shape the kind needs (an `Optional` is exactly a `U8` flag then the value, an `Enum` a `U32` tag then at least one payload slot with distinct non-empty variant names, a `Struct` one distinct non-empty field name per local, members scalar, the group named); **(3)** a `CallArg::Group` names a declared group whose members match the parameter's fields in count and element type; **(4)** a group is never passed to a buffer parameter, and no statement stores a whole group (an aggregate is never stored to memory, which keeps views and memdesc objects out); **(5)** every member is in scope at the call (`UseBeforeLet` / `OutOfScope`), and a barrier callee needs a uniform group like a uniform `CallArg::Struct`. The oracle runs groups (it reads the members as scalars and binds them to the callee's fields in order). **`unpopped-cpu-c` declines a kernel that declares a group by name** (it does not reassemble a struct, optional or enum and never drops a member local); any other emitter MAY reassemble and MUST NOT drop a local. Scope: shape A2 (`docs/options-u52-aggregate-locals.md`); typed aggregate expressions (A1: a field of a field, an aggregate selected by a condition) are not here and would be a breaking `ScalarExpr` batch.

---

## `0.66.2` — docs: ROADMAP status corrections and the status-is-a-claim rule

A preamble sentence (a row's status column is a claim: confirm a row is unbuilt with a symbol grep and a control before naming it as work, PM 2026-11-28) and corrected status text, each row re-read in full against its symbol: built U42 (#465), U56 (#406), U58 (#401), U60 (#408), U67 (#440), U69 (#487, #536, #539, #541, #543), U70 (#513), U71 (#533); partly built as "built: X; open: Y" (U1, U2, U9, U11, U37, U47, U59, U64, U68, E1, E5); E18 done; U8, U10, U22, U26, U4 wording fixed; E9's citation; U40 and U66 marked as duplicates of one piece of work. Not edited, for the owner lane to confirm: U3, U5, U7, U8c, U12, U19, U24, U25 (long rows not fully re-read) and the rows that depend on code outside this repo (E2, E3, E7, E13, E16 residual, U20 b). Docs only. Also deletes the rows that landed and were still listed: U40 and U66 (`AllocDecl::init`, 0.65.2), U45 (`Leniency::per_op_rounding`, 0.65.3) and U44 and U55 (the libm members and `Stmt::ScheduleHint`, 0.66.0).

---

## `0.66.1` — docs: design notes (callee layouts, U55 scheduling hints, libm members) and a callee-layout test (four notes)

`docs/design-dynamic-layout.md` section 10 (a layout on an allocation passed to a callee: the oracle already applies it, measured by `tests/kernel_module_layout.rs`; the gap is cpu-c's affine buffer ABI; layout parameters, not a tensor descriptor), `docs/options-u55-scheduling-hints.md` (three carrier options, recommend one `Stmt::ScheduleHint` with a non_exhaustive kind), `docs/options-u52-aggregate-locals.md` (aggregate locals as named groups of scalar locals, additive, with the take chain counted against the typed-value alternative), `docs/options-libm-members.md` (the 22 libm members of the next breaking release with the tiers read from the CUDA Programming Guide, twice, by different methods; the integer-operand shape question for the PM). Docs and one test only.

`docs/design-resident-block-scheduler.md` (U76: a seeded scheduler that keeps every block resident and yields at atomic, fence and wait statements; the sequential order stays the default; a deadlock reports a typed trap), `docs/options-u48-device-effects.md` (U48: `Sleep`, `Trap` and `Print` statements, one breaking release; the register reads (a) are held for a patent read), `docs/design-device-launch-and-recursion.md`. Docs only.

---

## `0.66.0` — **BREAKING**: the CUDA libm set (22 `UnaryOp`/`BinaryOp` members), `Stmt::ScheduleHint`, and `cfamily::binary_f32`/`binary_f64` return `Result`

**Three breaking items, one release.** **(1) `Stmt::ScheduleHint { hint: ScheduleHint }`** (ROADMAP U55, `docs/options-u55-scheduling-hints.md`) with the `non_exhaustive` `ScheduleHint { Barrier { mask }, GroupBarrier { mask, size, id } }`: `Stmt` is exhaustive, so **every exhaustive `match` on `Stmt` stops compiling until it names the new variant; the arm is "ignore it"** (a scheduling hint means nothing: the oracle ignores it, `check_kernel` refuses only a `GroupBarrier` of size 0 with `KernelError::ScheduleHint`, it is accepted anywhere including divergent control, an emitter may lower it to `__builtin_amdgcn_sched_barrier(mask)` or ignore it, ignoring it is always correct, and it is never a fence or a barrier). cpu-c ignores it; the fixtures table gains its fixture (52 `Stmt` variants). **(2) The libm members** (ROADMAP U44 and the set, `docs/options-libm-members.md`): `BinaryOp::{Hypot, Rhypot, Ldexp, RemIeee, Fdim, Jn, Yn}` and `UnaryOp::{Erfinv, Erfcinv, Erfcx, Normcdf, Normcdfinv, Tgamma, Sinpi, Cospi, J0, J1, Y0, Y1, CylBesselI0, CylBesselI1, RoundAway}`; `BinaryOp` and `UnaryOp` are exhaustive, so **every exhaustive `match` on either stops compiling until it names the members**; the arm is a C-family spelling or a decline by name (`hypot`, `ldexp`, `remainder`, `fdim`, `round`, `tgamma` are C99; `rhypot`, `erfinv`, `erfcinv`, `erfcx`, `normcdf`, `normcdfinv`, `sinpi`, `cospi`, the Bessel functions, `jn`, `yn` have no portable C99 spelling), an accuracy tier where the vendor gave one (`contract.rs`: "CUDA Programming Guide 5.6 (v13.5 page dated 2026-10-31), Table N; observed maxima, not guarantees; read raw HTML 2026-11-28"; the guide says the figures are "the maximum observed ... derived from extensive, though not exhaustive, testing. Therefore, they are not guaranteed"; the Bessel functions, `Jn` and `Yn` have no ULP figure over their whole domain and are rated unbounded) and a cost row (`optimize.rs`); the plan layer names none of them. `RoundAway` is C `round` (half away from zero) and is **not** `UnaryOp::Round` (`rint`, ties to even); the walker maps `round`/`roundf` only to it. `Ldexp` (also `scalbn`, `scalbln`), `Jn` and `Yn` carry their integer operand as the same float type, accepted only when syntactically an integer (a `Cast` from an integer type or an integer-valued constant within `2^24` for `F32` / `2^53` for `F64`): `KernelError::NonIntegerExponent` otherwise; an emitter casts it back (`ldexpf(x, (int)n)`). The oracle computes `Hypot` (platform libm, **not an independent reference**), `Rhypot`, `Ldexp`, `RemIeee`, `Fdim`, `RoundAway`, `Sinpi`, `Cospi` and `Normcdf`; the rest have no reference yet and are **refused by name** by the typing gate (`TypeError::OpNotComputed`) on the kernel and plan paths, never a panic (one table test over all 22). **(3) `cfamily::binary_f32` and `binary_f64` return `Result<String, SpellError>`** (they panicked on an integer-only operation and would have on the CUDA-only members); `SpellError` gains `NoPortableUnary`, `NoPortableBinary` and `IntegerOnlyBinary` (`non_exhaustive`); `TypeError` and `KernelError` gain `OpNotComputed`, `NonIntegerExponent` and `ScheduleHint` (`non_exhaustive`). **Migration, per consumer** (files naming a sibling at each repo's origin/main, 2026-11-28; controls: each query finds its known hits): `Stmt` chain (files naming `Stmt::Assume`) / `BinaryOp`-`UnaryOp` chain (files naming `UnaryOp::{Lgamma, Cbrt, Erfc}` or `BinaryOp::{Atan2, Nextafter}`) / `binary_f32`-`binary_f64` call sites: **baracuda** 2 / 5 / one import and about 24 call lines (`?` or `.map_err`); **bonefish** 1 / 1 / 2 sites; **vulkane** 12 / 5 / none (its `binary_f32` is its own function); **openclownfish** 1 / 5 / none; **fishstringer** 2 / 3 / none; **rockfish** 2 / 2 / none; **fuel** 0 / 0 / none; Unpopped itself 9 / 19 / cpu-c. **Includes 0.65.3 (U45 per-op rounding, `Leniency::per_op_rounding`), which was not published separately.**

---

## `0.65.3` — added: `Leniency::per_op_rounding`, an opt-in per-operation rounding evaluation in the oracle (U45)

`Leniency::per_op_rounding` (set with `Leniency::with_per_op_rounding()`, used through `run_launch_lenient`): the launch oracle rounds every floating operation at its own type instead of the default of one rounding per statement at `f64` (`docs/ir-numerics-qualifiers.md` 6b), so it is the reference for the **unfused** result of a cancellation such as `x*x - 1` at `x = 1 + 2^-12` (`2^-11` per operation, `2^-11 + 2^-24` by default), which an emitter's bit-exact test (vulkane's NoContraction proof, the directed-rounding work of U43) could not discriminate by value. **No default change**: the flag is off in `Leniency::default()`, `strict()` and `all()`, and every existing test is written against the default. An `Fma` stays one rounding in both modes; an expression that is exact either way, and an `F64` kernel, are unchanged. Tests: one case per operation kind (`Add`, `Sub`, `Mul`, `Div`, `Sqrt`, `Exp`, `Pow`, `Atan2`: `(a OP b) - R` is exactly `0` per operation and not by default), the `Fma` rule, the cancellation example. Additive (`Leniency` is `non_exhaustive`).

---

## `0.65.2` — added: `AllocDecl::init`, an initial table on a `Constant` or `Private` allocation (U40/U66)

`AllocDecl::init: Option<Vec<i128>>` (`with_init`; one value per element by logical index, a float as its bit pattern; absent when none, so a kernel without one keeps its text and revision hash) and `KernelError::AllocInit`. `check_kernel`: only `Constant` or `Private`, a `Static` extent, one value per element each in the element's range, no layout beside it; a store into a `Constant` table stays refused. The oracle reads a `Constant` table (read-only, the same in every block) and gives every thread its own `Private` copy; a `Constant` allocation with no values stays unreadable. `unpopped-cpu-c` spells both and declines by name where a table would be dropped (a callee, a Device barrier, a peer access, several devices, a `Constant` with no values). The walker half (lifting `__constant__`/`static const` arrays) is not built; the other emitters keep declining until they opt in. Additive (`AllocDecl`, `KernelError` non_exhaustive).

---

## `0.65.1` — added: `unpopped-cpu-c` spells a static `AllocDecl::layout`; a layout (static or `dyn_layout`) on a `Private` allocation

**cpu-c spells the static T1 allocation layout** (and its swizzle), as it spells a `dyn_layout`: the physical offset is C arithmetic over constants (colexicographic coordinates over the flattened shape times the strides, then the swizzle's XOR on the element offset), with no launch check because `check_kernel` already proved the layout injective and inside the extent. An `align_bytes` is accepted only with a swizzled layout (the serial C places no memory); an alignment on its own, and a layout in a kernel that would bypass it (a callee, a Device barrier, a peer access, several devices, `Mma`/`MatrixLoad`/`MatrixStore`), are still declined by name. `kernel_alloc_layout_declines` flips to accepted-with-control; new `kernel_alloc_layout_emit_agrees` (the C against the oracle, two layouts, plain and swizzled; mutants: each offset term zeroed, the swizzle XOR turned into an OR). **A layout on a `Private` allocation** (`docs/design-dynamic-layout.md` section 9): `check_kernel` accepts `layout` and `dyn_layout` on `Private` as well as `Shared` (a `Private` array is one per thread, so the layout aliases nothing); a swizzle on `Private` is refused by name ("a Private array has no banks"); `Global` stays refused (`AllocSpace`: a global array is a buffer parameter with its own shape and strides); `Constant`, `Tensor` and `Tile` are refused with a message naming the accepted spaces. cpu-c spells `sh<i>[t * extent + offset]`; `kernel_private_layout_emit_agrees` (oracle against a Rust reference across a barrier, the C against the oracle, the dynamic launch refusal as status 4, mutants: a zeroed offset term, the per-thread slice dropped). Additive; `unpopped-cpu-c` and `check_kernel`.

---

## `0.65.0` — **BREAKING**: `cfamily::unary_f32` / `unary_f64` return `Result<String, SpellError>`

`unpopped::cfamily::unary_f32` and `unary_f64` return `Result<String, SpellError>` instead of a `String`: they used to panic on `Popc`, `Clz` and `Brev` (integer bit operations the typing gate refuses on a float first) and now return the new `non_exhaustive` `SpellError::IntegerBitOp(op)`; every other operation spells exactly as before. `unpopped-cpu-c` maps the error to `Decline::UnsupportedDtypeForOp`. Migration: `?` or `.map_err` into the emitter's own declined-op path at each call (see `docs/emitter-migration-b1.md`); callers measured: baracuda-cuda-emit (2 delegating calls, about 28 wrapper sites: the compiler lists them) and bonefish-sycl-emit (2 calls). `binary_f32`, `binary_f64` and `binary_int` still panic and are unchanged.

---

## `0.64.9` — added: `unpopped-cpu-c` emits `AllocDecl::dyn_layout`; `DynLayout::with_swizzle`

Two additive pieces of the dynamic layout (`docs/design-dynamic-layout.md`, section 8 is new). **cpu-c emits a `dyn_layout`**: the physical offset is C arithmetic over the scalar parameters, and the oracle's launch-time proof (shape leaves at least 1, no negative stride, size equal to the extent, every offset inside it, within the 4 Mi cap, no two indices on one offset) is emitted at the top of the kernel function and returns **status 4** exactly where the oracle traps with `KernelTrap::DynLayout`. Declined by name where the layout would be bypassed: a callee, a Device barrier, a peer access, several devices, `Mma`/`MatrixLoad`/`MatrixStore` or a call that passes the array; a struct-field parameter is not spelled. **A swizzle on a `DynLayout`**: `DynLayout::with_swizzle`/`swizzle` (canonical text `swz(B,M,S)(shape:stride)`, unchanged for a layout without one); `check_kernel` checks the rules that need no value (base at least the element width, `align_bytes` a multiple of the period), and the oracle and the C check at the launch that the swizzle's period divides the bound extent (a trap by name, status 4). The swizzle is XOR-bit data and an offset function only: no lookup-table encoding, no tensor-map or descriptor object, no emitted swizzled copy. cpu-c accepts the `align_bytes` a swizzled `dyn_layout` requires (the serial C does not place memory). Tests: the C against the oracle over three layouts and sweeps of argument sets; mutants (each offset term, the injectivity run, the period test, the swizzle XOR at the check and at the access) change the status or the bytes; an exact shift constant of the XOR is not observable through logical accesses (any bijection gives the same bytes), as for the static swizzle.

---

## `0.64.8` — additive: `Layout::zipped_divide_exact`

`Layout::zipped_divide_exact`: `zipped_divide` for an exact tiling, `LayoutError::NotDivisible` when a tiler's size does not divide its mode (the primitive rounds the number of tiles up, so its last tile reaches past the layout: 4 over 6 reaches offset 7 of 6). `zipped_divide` keeps accepting a residue, as CuTe's primitive does, and its rustdoc now says so and names the sibling. Additive; agreed with `unpopped` over refusing on the primitive (a breaking cut with no caller asking for it that the sibling does not serve). Sweep test over 144 (extent, tile, stride) cases with positive controls on both arms; two mutants caught.

---

## `0.64.7` — ci, the CodeRipper portfolio workflow repinned to v0.48.14 (af3d6876)

The `portfolio` job in `.github/workflows/verify.yml` moves from coderipper `467fd259` (installs CodeRipper 0.48.1) to `af3d6876` (tag `v0.48.14`, installs CodeRipper 0.48.12), the newest published tool. No rule is silenced and no code changes; if the newer tool reports a finding the portfolio check was blind to, it is answered on the PR, never configured away.

---

## `0.64.6` — test-only: an exhaustive sweep of the dyn_layout launch-time bind against a brute-force predicate

`kernel_dyn_layout_sweep`: over every (m, n, ld) in 0..=13 (2744 argument sets) the oracle accepts exactly the sets a hand-written double-loop predicate accepts (valid shape, size == extent, offsets distinct, cosize inside the extent), runs the 19 accepted ones to the identity value and traps the rest as `KernelTrap::DynLayout`. Three wrong predicates (no injectivity, no extent bound, no size rule) each disagree with the oracle somewhere; a column-major bind is swept the same way. No src edit.

---

## `0.64.5` — test-only: the CuTe 3/66 dynamic-mode pin flipped to DynLayout (after #536)

`kernel_c_recipes_tiled`: the "dynamic mode declined by name" test became `dyn_layout_binds_runtime_modes_to_a_static_layout`: `(m,n):(lda,1)` parses as a `DynLayout`, binds to `(5,6):(8,1)` and to a different layout at another launch, an unbound parameter is refused, and `Layout` itself stays static. `cargo test -p unpopped --test kernel_c_recipes_tiled` 9 passed; clippy clean.

---

## `0.64.4` — additive: `DynLayout`, `AllocDecl::dyn_layout`, `KernelTrap::DynLayout`, `LayoutError::UnboundParam`

A layout whose shape and stride leaves may be scalar parameters of the kernel (CuTe rows 3 and 66, `docs/design-dynamic-layout.md`). `unpopped_vocab::layout_algebra::{DynLayout, DynTuple, Dim}`: a family of static layouts indexed by a launch's arguments; `DynLayout::bind` returns an ordinary `Layout`, so the layout algebra stays static (there is no `composition` or `zipped_divide` on an unbound layout). `AllocDecl::dyn_layout` (canonical text `(?0,?1):(?2,1)`, absent when none, so a kernel without one keeps its text and revision hash). `check_kernel` checks the static half (a `Shared` allocation, one layout not two, every parameter an integer scalar parameter); the oracle binds at launch and runs the existing enumerating checker on the bound layout (size equals the extent, range, injective), trapping with the new non_exhaustive `KernelTrap::DynLayout` before the first statement. `unpopped-cpu-c` declines a `dyn_layout` by name. `AllocDecl`, `KernelTrap` and `LayoutError` are non_exhaustive, so additive; a swizzle on a `DynLayout` is refused (not offered).

---

## `0.64.3` — tests, residue tiling refusal by name and composition_within bounds

The residue-tiling finding is split: `zipped_divide` still accepts a non-dividing tile (pinned), while `local_tile`, `inner_partition`, `outer_partition` and `local_partition` refuse it with `NotDivisible`, asserted by an exhaustive e1..24 x t1..8 sweep. `composition_within` is pinned: it accepts exactly the 972 in-extent cases and refuses the other 6084 with `ExceedsExtent`. Verified by two seeded mutants (threshold off by one, divisibility check removed), both caught by value.

---

## `0.64.2` — docs, the oracle limit on forward progress between blocks, ROADMAP U76

`oracle/kernel_launch.rs` now documents that blocks run sequentially in index order, so a spin on a later block's write is `KernelTrap::CrossBlockWait` (acquire-class spin) or `StepLimit` (a `Relaxed` spin) where hardware completes, and what a kernel that needs inter-block progress can use today. ROADMAP U76 schedules the resident-block interleaving scheduler. No code change.

---

## `0.64.1` — additive: `Layout::composition_within`, `check_launch_limits`, `ExecId::SubgroupCount`, `KernelFn::spec_consts`; fix: `local_tile` refuses a non-dividing tile

Five leaves, one commit each. **Fix (behaviour change, not a signature change):** `Layout::{inner_partition, outer_partition, local_tile, local_partition}` return `LayoutError::NotDivisible` when a tiler's size does not divide its mode, instead of rounding the tile count up (4 into 6 reached offset 49 of 36); no caller outside `unpopped-vocab` existed (grep at origin/main). **Added:** `Layout::composition_within` and the non_exhaustive `LayoutError::ExceedsExtent` (refuses `cosize(rhs) > size(lhs)`; `Layout::composition` is unchanged and now documents its extension rule). `kernel_interface::check_launch_limits(kernel, &TargetCapabilities)` and the non_exhaustive `LaunchLimitError` (block threads against `max_threads_per_block`, subgroup range against `warp_size`). `ExecId::SubgroupCount` (non_exhaustive `ExecId`; the oracle reads it, cpu-c declines by name). `KernelFn::spec_consts` (`SpecConst`, `SpecValue`, `with_spec_const`, `KernelError::BadSpecConst`): the oracle binds the default, cpu-c declines by name; an empty list is not serialized so a kernel without one keeps its revision hash; also documents `BarrierKind::Named`/`NamedArrive` `count` (doc only). Each leaf has red-first tests and seeded mutants that were caught.

---

## `0.64.0` — feat!, U50 `Stmt::Assume` (BREAKING), a value fact the oracle checks (`KernelTrap::AssumptionViolated`)

`Stmt` gains `Assume { cond }` (`tl.assume`, `multiple_of`): each thread that reaches it states that `cond` holds; undefined behaviour on a device when false, a typed trap in the oracle (`KernelTrap::AssumptionViolated`, `non_exhaustive`), so a front end that lowers a fact gets it checked on every oracle run. It reads and writes nothing, orders nothing and is uniform-safe. **Breaking: `Stmt` is exhaustive, so every exhaustive `match` on it must name the new variant** (docs/emitter-migration-b1.md, U50): an emitter may lower it to an optimiser hint or ignore it (`unpopped-cpu-c` ignores it) and must not rely on it otherwise. `max_contiguous` / `max_constancy` (several lanes) are ROADMAP U50b. Verification: touched tests (kernel_assume 6, cpu-c kernel_assume 1, the fixture guards), clippy and fmt; the full gate was NOT run (oracle/** path).

---

## `0.63.30` — feat, a directed rounding at f64 in a kernel (ROADMAP U43): `numerics_f64` and the oracle

A `Qualified` `Add`, `Sub`, `Mul`, `Div`, `Fma` or `Sqrt` over **f64** under `TowardZero`, `TowardNegInf` or `TowardPosInf` now passes `check_kernel` and runs in the oracle. The reference is the new `unpopped::numerics_f64` (`directed_f64`, `eval_qualified_f64`): exact integer arithmetic in a 256-bit frame and ONE directed rounding, independent of the host rounding mode, checked bit for bit against 734 rows of an independent Python exact-rational generator (`tools/gen_f64_directed_vectors.py`; subnormal results, overflow per IEEE 754 7.4, exact cancellation and signed zero included). `ftz` and `approx` at f64 and the half types stay a named `TypeError::IllegalQualifier`; a plan with an f64 qualifier is still refused at the plan gate; `unpopped-cpu-c` declines it by name. Emitters: an emitter with no f64 directed spelling must decline such a kernel by name (docs/emitter-migration-b1.md, U43). Additive. No operand-sign `RoundMode`. Verification: touched tests only (numerics_f64_directed, kernel_qualified_dtype, numerics_qualifiers, numerics_spelling, changelog_fragments, kernel_f128, union_batch1_dtypes, cpu-c kernel_qualified_f64_declines), clippy and fmt; the full gate was NOT run (oracle/** path).

---

## `0.63.29` — docs, ROADMAP U72 to U75, the tile rules the WMMA and Apple shapes cannot meet yet

ROADMAP gains U72 (an `F16` accumulator for `TileMma`), U73 (TF32 as a tile element), U74 (integer `TileMma`, `s8`/`u8`/`s4`/`u4` into `s32`) and U75, from the coverage table of `unpopped-mma`'s #525 (`docs/mma-atom-coverage.md`). Each names its path; none is declined for lack of a consumer. No code change.

---

## `0.63.28` — test: WMMA (f16, bf16, f64) and Apple simdgroup 8x8x8 shapes run as T2 tile conformance kernels (additive)

`tests/kernel_tile_shapes.rs` runs WMMA m16n16k16, m8n32k16, m32n8k16 (f16, bf16 over f32) and m8n8k4 (f64) and Apple 8x8x8 (half, bfloat, float) through `TileLoad`/`TileMma`/`TileStore` on the oracle against a hand-written product, with A, B, C inside padded buffers (stride and origin checked, D's border sentinel must survive) and two value mutants per shape (C dropped; A at the wrong origin) that must disagree. `docs/mma-atom-coverage.md` records what the tile rules do not admit (f16 accumulator, tf32, integer and b1 WMMA) as ROADMAP candidates. `encode_float` into an F6 buffer now panics with a named reason instead of the generic unsupported-dtype text (unreachable today). Verified: `cargo test -p unpopped --test kernel_tile_shapes --test kernel_tile`, clippy clean.

---

## `0.63.27` — tools, `tools/gate-locked.sh` is first come first served (a ticket queue), with `--status`

The gate lock (`C:/cb/gate.lock`, an atomic `mkdir`) was won by whoever polled first after a release (every 30 s), so a waiter could starve for hours behind lanes that polled better (seven mma gates, leaves and E3 queued behind one lock, 2026-11-28). A caller now takes a ticket (`mkdir C:/cb/gate-queue/<epoch ms>-<pid>-<worktree>`) and only the lowest live ticket may try the lock; a ticket whose pid is dead or whose heartbeat is older than 3 h is removed by the next poller and logged; the ticket is dropped on taking the lock and on exit, interrupt and termination; an unusable queue directory means no queue (never blocked); `tools/gate-locked.sh --status` prints the holder and the numbered queue. The lock itself is unchanged, so a worktree whose copy of the script predates this change still races for the lock and can overtake a ticketed waiter: the fix reaches a lane when it has merged `main`. Verified by `tools/test-gate.sh` (the older of two waiters runs first although the newer polls far more often; three waiters in order; dead and heartbeat-stale tickets; a live older ticket holds the line; a killed waiter leaves no ticket; a dead holder; an unusable queue directory; `--status`), with a take-any-ticket mutant the same assertions catch. Tools and docs only: no code path of the crates.

---

## `0.63.26` — E3 slice 2b, `F128` (binary128) is a kernel dtype the oracle computes

`check_kernel` accepts a kernel that declares `F128` and the oracle runs it with `soft_f128` (`oracle/kernel_f128.rs`; the value is `Val::Raw(bits, F128)`, so a `Load`, a `Store` and a local copy move the 16 bytes verbatim): `Add`, `Sub`, `Mul`, `Div` (one rounding to nearest even each), `Unary(Neg)`, `Unary(Abs)`, the six comparisons (a result of `1` or `0` in `F128`; a NaN is unordered, `+0 == -0`), `Select` (an `F128` condition is taken when it is not zero, a NaN included), and `Cast` to and from `F32`, `F32Strict`, `F64` and the integers (to a float: nearest-even only, `ClampFinite` stops an overflow at the largest finite value; to an integer: any of the five rounding modes, `Saturation::Clamp`, a NaN is 0; from an integer: exact, rounded to nearest even beyond 113 bits). **Every other node over an `F128` operand is refused by name** (`TypeError::F128Operation`: `Fma`, `Sqrt`, the other unary and binary operators, `Qualified`, `Bitcast`, packing, a `Select` whose arms are not `F128`), a `Cast` to the 16-bit and 8-bit floats, the MX elements or a wide integer is `IllegalCast`, and a collective, an atomic or a raw access over an `F128` is refused by the existing type rules: nothing outside the computed set reaches the oracle (the F6 lesson). A scalar `F128` argument bound from an `f64` is exact. The one switch is atomic: `DtypeNotComputed` drops `F128` and the pinned set test (`the_declined_set_is_exactly_the_two_fp8_rows`) changes in the same change; **additive**: a refusal loosened, one new `TypeError` case (`non_exhaustive`). `unpopped-cpu-c` declines an `F128` kernel by name (`kernel_f128_declines.rs`); `docs/emitter-migration-b1.md` carries the note every other emitter needs. The binary128 is integer words; NaN is the canonical quiet NaN. Verified by `tests/kernel_f128.rs` (every operation of the 1,339 vectors of the independent Python reference through a kernel, the comparisons and NaN/zero cases, copy, neg/abs, select, every cast direction and mode, saturation, a scalar argument; **UNVERIFIED against a third-party binary128 library**), `tests/kernel_f128_refusals.rs` (each refusal beside a control), `tests/union_batch1_dtypes.rs` (the pinned set), and 21 seeded mutants caught (swapped operands, a cmp swapped, NaN handling, select arms, neg/abs, the condition, signed/unsigned integer sources, each clamp, the NaN-to-integer rule, and the checker admitting `Fma`, a mixed `Select` or a directed narrowing).

---

## `0.63.25` — E3 slice 2a, `soft_f128` conversions (`to_f32`, `from_f32`, `to_i256`) and 1,339 vectors against an independent reference

`F128` gains `to_f32` (one rounding from the exact value, never through `f64`: a path through `f64` double-rounds a value a hair either side of an `f32` tie, which the vectors pin), `from_f32` (exact), and `to_i256(mode)` (the value rounded to an integer under any of the five rounding modes as a 256-bit two's-complement word, or `None` for a NaN, an infinity or a magnitude of 2^255 and above, for the caller to saturate). Additive: new methods, nothing existing changes, `F128` is still not a kernel dtype (`check_kernel` keeps declining it until the oracle runs it end to end: slice 2b wires Load, Store, arithmetic, compare, `Select` and `Cast` and flips that in one commit).

`tests/soft_f128_vectors.rs` checks every operation against `tests/data/soft_f128_vectors.txt`, produced by `tools/gen_f128_vectors.py`, a separate implementation (exact rational arithmetic, round to nearest even, sharing no code with `soft_f128.rs`): add, sub, mul and div over every pair of 10 specials (zeros, subnormals, the largest finite value, infinities, NaN) and 90 seeded random pairs from every binade region (ties and near-cancellation included), `tof64`, `tof32` (with 80 rows a hair either side of an `f32` tie), `fromf64`, `fromf32` and the five integer roundings. **Provenance:** the generator and the data are the unpopped lane's own work (no third-party code and no copied vectors; the Python standard library only, `fractions`, with its own seeded splitmix64 generator: the `random` module is not used), under the repository's licence (`MIT OR Apache-2.0`, stated in the script). **UNVERIFIED against a third-party binary128 library** (none is installed here): the check is two independent implementations agreeing. Both agreed on the first run of the arithmetic rows; the 26 first differences in the conversion rows were the generator losing the sign of a zero, fixed there. 9 seeded mutants caught (the ties-away mutant needed 12 exact half-integer rows and 8 either side of one) (a swapped or un-negated subtraction, the tie rule rounding up or down, the far-operand cutoff, a zero-sum sign, the `f32` path through `f64`, floor and ceil swapped, ties-away as ties-even, a sub-half remainder, a flipped `from_f32` sign).

---

## `0.63.24` — additive: oracle: F6E2M3 and F6E3M2 are held in an 8-bit container and no longer declined by `check_kernel`; the e3m2/e2m3 mma atoms run

The oracle stores an F6 element as one byte, the six value bits low and the two high bits zero (PTX ISA 9.5 s5.2.3 p. 43; `docs/design-f6-storage.md`): a read takes the low six bits (the local holds the canonical element, so a same-type copy of a byte with garbage padding stores zero there too), every write stores zero above them. `types::elem_size` gains the arm (`elem_bits` stays 8, not sub-byte); `check_declared_dtypes` declines exactly `F128`, `F8E3M4`, `F8UE4M3` again (the `DtypeNotComputed` rustdoc and `tests/union_batch1_dtypes.rs` follow). `tests/f6_storage.rs`: every code of both formats round-trips through a `Private` fragment and a buffer, clamps at the largest finite value, and pins both padding rules, with `F4E2M1` as the control. The `nvidia_m16n8k32_{e3m2,e2m3}_f32` atoms now run in the oracle. Single source (PTX). No new `Stmt`, `ScalarExpr` or `ElementKind`.

Additive: a kernel `check_kernel` refused with `DtypeNotComputed` for declaring an F6 type (the 0.63.5 hotfix) is now accepted and runs; nothing that was accepted changes behaviour, and no public item is removed or changed.

---

## `0.63.23` — U68, Fp8E4M3FN and Fp8E5M2 are kernel-layer Cast endpoints

`types::is_cast_float_endpoint` lists the two OCP FP8 formats and `float_format` gives `Fp8E5M2` its `(5, 2)` layout, so a kernel `Cast` to and from `F32` (and the other float and integer endpoints) is defined: `Fp8E5M2` goes through the IEEE-shaped encoder (bias 15, infinity and NaN, largest finite `0x7B` = 57344; `ClampFinite` stops at 57344 instead of the infinity), and `Fp8E4M3FN` through a new `cast_ref::encode_e4m3fn` (bias 7, no infinity, one NaN pattern per sign `S.1111.111`, largest finite `0x7E` = 448, smallest subnormal `0x01` = 2^-9). For `Fp8E4M3FN`, `Wrap` makes an overflow (an infinity included) the NaN of its sign, `ClampFinite` the largest finite value of its sign, and a directed rounding mode pointing away from the overflow stops at 448; a NaN keeps its sign. **The IR rule, UNVERIFIED against a vendor conversion** (a vendor instruction that differs is the vendor's to declare). A kernel could already load and store 8-bit float buffers byte for byte; only the `Cast` was `IllegalCast`. Additive: a refusal loosened. `unpopped-cpu-c` has no spelling and declines a kernel with such a `Cast` by name. Verified by `tests/kernel_fp8_cast.rs` (hand-worked codes, all 256 codes decoded by the oracle's own independent FP8 decoder and re-encoded by `cast_ref`, ties-to-even, overflow, the directed modes; 5 seeded mutants caught) and cpu-c's `kernel_fp8_cast_declines.rs`.

---

## `0.63.22` — additive: NVIDIA mma.sync 1-bit atoms m8n8k128, m16n8k128, m16n8k256 with `.and.popc` / `.xor.popc` (U7 theme 3)

`MmaAtom::nvidia_{m8n8k128,m16n8k128,m16n8k256}_b1_s32(BitOp)` as data, plus the additive `BitOp { And, Xor }` and `MmaAtom::with_bit_op` / `bit_op()` (`None` for every existing atom, `MmaAtom` is `non_exhaustive`); the oracle counts the set bits of `A op B` into one s32 per C element and the atoms run in it. Layouts from PTX ISA 9.5 sections 9.7.16.5.5, 9.7.16.5.12, 9.7.16.5.13 (single source). No `Stmt`, `ScalarExpr` or `ElementKind` change.

---

## `0.63.21` — docs: design note `docs/design-f6-storage.md` for oracle storage of F6E2M3 and F6E3M2 (8-bit container)

Docs only. The oracle has no container for a 6-bit float, which is why `check_kernel` declines them by name and the e3m2/e2m3 `mma.sync` atoms are placement-only. Proposal: one element per byte, the six value bits low and the two high bits zero, as PTX ISA 9.5 s5.2.3 (p. 43) and the m16n8k32 fragment tables (Figures 91, 93-95) hold them; packed 6-bit stays a bulk-copy format. Single source.

---

## `0.63.20` — docs: design note for a layout whose modes may be kernel scalar parameters (CuTe 3 and 66)

`docs/design-dynamic-layout.md`: a `DynLayout` bound to a static `Layout` at launch and checked by the existing enumerating checker.

---

## `0.63.19` — tests: restore the oracle runs of the unsigned and mixed 8-bit k32 atoms; pin the 4-bit nibble order outside the harness

Review findings (Pip, relayed by pm-kernels): the fold lost `agrees(&atom, k32)` for the u8, s8/u8 and u8/s8 `m16n8k32` atoms, so they were placed but no longer run; it is restored, and each loop of `tests/mma_atoms_8bit.rs` now asserts that every atom it names was run (`support::ran`). New `tests/mma_nibble_order.rs` fixes the 4-bit packing order on the byte `0x21` (element 0 is the low nibble) through the oracle's own load for I4, U4 and E2M1, and checks the harness packs the same bytes. Tests and harness only.

---

## `0.63.18` — additive: `MmaAtom::with_groups` and the Volta f16 m8n8k4 atoms (four independent 8x8x4 MMAs per warp; U70)

`MmaAtom` gains `groups` (1 for every existing atom) and a `(group, local lane) -> subgroup lane` map (`with_groups`, `groups()`, `subgroup_lanes()`, `group_lane()`; `non_exhaustive`, serde default), `check_mma` requires a launch subgroup of `lanes * groups`, and the oracle runs each group from its own lanes only. Constructors `MmaAtom::nvidia_m8n8k4_f16(Major, Major, acc)` with `Major { Row, Col }` per operand and an f16 or f32 accumulator (the oracle rounds a half-width accumulator once). The cpu-c emitter refuses a grouped atom by name. Layouts from PTX ISA 9.5 section 9.7.16.5.1 (Figures 49-55, single source); design `docs/design-mma-groups.md` (option A accepted by `unpopped`).

---

## `0.63.17` — Pip's review of #498: a scheduled callee is pinned, a partial ScheduleSpec loads, and every changelog fragment is checked

`tests/kernel_schedule_declines.rs` gains a test that a called function (not the entry) that sets a schedule field is declined by name by `lower_module` (the entry-only loop mutant fails it; the three earlier tests passed it). `ScheduleSpec` loads from a document that states only the fields it sets (`#[serde(default)]`, additive: the unstated fields are the defaults), pinned with a wrong-type control. `tests/changelog_fragments.rs` checks every `changelog.d/*.md` against the rule of `tools/stamp-version.py` (a first line `kind: ...`, a `---` line, a non-empty entry), with the broken fixtures and an in-memory scan as controls, so a malformed fragment fails on the PR that adds it, not at the stamp. No behaviour change beyond the loading.

---

## `0.63.16` — Added: shared subnormal probes for measuring a device's exactness (`unpopped::exactness::probe::subnormal_probes`) (U59 slice 2)

Non-breaking and additive. Unpopped never probes a device; an emitter lane's harness does. `subnormal_probes(dtype)` (`F32`, `F16`, `Bf16`) returns the operand sets such a harness should run, each with the bits a subnormal-preserving device must give: a subnormal **operand** with a subnormal result and with a **normal** result, a subnormal result from normal operands, subnormal add, **two-rounding** `a * b + c` (`ProbeOp::MulAdd`) and **fused** `fma` (`ProbeOp::Fma`) on the same operands (they differ: `s * 0.5 + s` is `s` unfused and `2 s` fused, so a harness must run the one it means), a product that underflows to a subnormal and is added back, and infinity, NaN and plain-normal controls so a mismatch there is told apart from a flush. Wanted by vulkane after its Metal measurement (f32 and bf16 flush subnormals, f16 preserves) found its shared pairs never reached a subnormal. Expectations come from exact `f64` arithmetic and one rounding, and `tests/exactness_probes.rs` checks each against the host's own arithmetic (native `f32`, the `half` crate) and that a simulated flushing device disagrees with every subnormal probe and no control. Rides after U59 slice 1 (`kernel_key`, `for_kernel`, `admit_kernel`).

---

## `0.63.15` — docs: design note `docs/design-mma-groups.md` for a `groups` field on `MmaAtom` (ROADMAP U70, f16 `m8n8k4`)

Docs only. Four independent 8-lane MMAs per warp (PTX ISA 9.5 section 9.7.16.5.1, Figures 49-55 cited by figure, text formulas read; single source); option A accepted by `unpopped`: additive `groups` plus a `(group, local lane) -> lane` map on `MmaAtom`, `MmaAtom` stays free-form.

---

## `0.63.14` — Docs: ROADMAP rows that waited for a consumer are re-dispositioned as unblocked and ranked lower (PM, 2026-11-26); U3 R2 to R4 get rows

Issue #114 (IR union I3) was the only issue labelled blocked-on:consumer; it and the ROADMAP rows U2b, U15, U21, U24, U36, E3 and I7 that said "waits for a consumer", "parked: no consumer" or "when a consumer asks" now carry a dated re-disposition: unblocked work, ranked lower, never a reason to idle (CireSnave 2026-10-24, 2026-11-11, 2026-11-19). New rows U65 (ProgramModel / BlockSpmd lowering) and U66 (Constant allocation initializers); U21 records the patent-read gate (no chart exists) and how a Texture space and the plan's Tile space merge. Docs only, no gate.

rockfish does not see the stop-before-arm problem (its hip-emit scans the body only). Docs only, no gate.

---

## `0.63.13` — additive: NVIDIA block-scaled mma.sync atoms m16n8k32 mxf8f6f4 and m16n8k64 mxf4nvf4 (U7 theme 3)

Two `MmaAtom` constructor families as data (`mma_blockscaled.rs`): `nvidia_m16n8k32_mxf8f6f4_f32(a, b)` (any of e4m3, e5m2, e3m2, e2m3, e2m1; ue8m0 scale per 32 k) and `nvidia_m16n8k64_mxf4nvf4_f32(sf, block)` (e2m1; ue8m0 per 16 or 32, ue4m3 per 16), f32 accumulator, scale operands via `with_block_scale`. SINGLE SOURCE: CUTLASS `mma_traits_sm120.hpp` and `mma_sm120.hpp` at `NVIDIA/cutlass` commit 5c179ede (BSD-3-Clause, notice kept in the module doc, sha256 recorded there); the PTX ISA 9.5 scale figures (46-48, section 9.7.16.3) are images and were not read, so the scale lane layout is not confirmed against them (the text agrees on which lanes supply SF_A and SF_B). Selectors fixed at 0. Placement-tested only. No `Stmt`, `ScalarExpr` or `ElementKind` change.

Three `MmaAtom` constructors as data (`mma_sm80_8bit.rs`): `nvidia_m16n8k32_{e3m2,e2m3,e2m1}_f32`, f32 accumulator. PTX ISA 9.5 section 9.7.16.5.10 (Figures 91, 93, 94, 95, pp. 572-576): one fragment table serves them and the 8-bit types; shape introduced in PTX ISA 8.7. Single source (CUTLASS not read). The e2m1 atom runs in the oracle; e3m2 and e2m3 are placement-tested only (the oracle has no element size for F6: `types.rs` "unsupported dtype ... (v1)"). No `Stmt`, `ScalarExpr` or `ElementKind` change.

Four `MmaAtom` constructors as data (`mma_fp8_k16.rs`): `nvidia_m16n8k16_{e4m3,e5m2,e4m3_e5m2,e5m2_e4m3}_f32`, f32 accumulator (the f16 accumulator form is not built). Layouts from the public PTX ISA 9.5 section 9.7.16.5.9 (Figure 87 p. 568, Figure 88 p. 570, Figure 89 p. 571; the fp8 types share the u8/s8 tables); single source (CUTLASS not read). No `Stmt`, `ScalarExpr` or `ElementKind` change.

Three `MmaAtom` constructors as data (`mma_int4.rs`): `nvidia_m8n8k32_int4_s32`, `nvidia_m16n8k32_int4_s32`, `nvidia_m16n8k64_int4_s32`, each taking the A and B element (`I4` or `U4`). Layouts from the public PTX ISA 9.5 sections 9.7.16.5.4 (pp. 543-545), 9.7.16.5.10 (pp. 571-575) and 9.7.16.5.11 (pp. 578-582); single source (CUTLASS not read). Tested by placement against the PTX `(row, col)` formulas only: the oracle cannot run a 4-bit fragment (a kernel may not Store a sub-byte element). No `Stmt`, `ScalarExpr` or `ElementKind` change.

Four `MmaAtom` constructors as data (`mma_sm80_8bit.rs`): `nvidia_m16n8k16_{s8,u8,s8_u8,u8_s8}_s32`. Layouts from the public PTX ISA 9.5 section 9.7.16.5.9 (Figure 87 p. 568, Figure 88 p. 570, Figure 89 p. 571); single source (CUTLASS not read for this shape). No `Stmt`, `ScalarExpr` or `ElementKind` change.

Four `MmaAtom` constructors as data (`mma_m8n8.rs`): `nvidia_m8n8k16_{s8,u8,s8_u8,u8_s8}_s32`. Layouts from the public PTX ISA 9.5 section 9.7.16.5.3 (A Figure 59 pp. 539-540, B Figure 60 pp. 540-541, C Figure 61 p. 542); single source (CUTLASS not re-read). No `Stmt`, `ScalarExpr` or `ElementKind` change.

---

## `0.63.12` — additive: tests and docs: WMMA and Apple 8x8 shapes as T2 tile products, docs/mma-atom-coverage.md (U7 theme 3)

`tests/kernel_tile_mma_shapes.rs` runs the WMMA `m16n16k16`, `m8n32k16`, `m32n8k16` (f16, bf16 into f32), the WMMA f64 `m8n8k4` and the Apple 8x8x8 shapes (half, bfloat, float into float) as `TileLoad`/`TileMma`/`TileStore` over `MemorySpace::Tile` against a triple loop. PTX ISA 9.5 section 9.7.16.1 Table 44 p. 510 and 9.7.16.4.1 (layout unspecified); MSL 4.1 section 2.4 p. 38 and 6.8. `docs/mma-atom-coverage.md` records every dense `mma` shape as done, TODO, blocked or held. No source change.

---

## `0.63.11` — docs, the participant-forms map (which shipped statements name participants) and the float collective NaN and signed-zero note

`docs/note-participant-forms-map.md` maps the shipped statements against the participant-naming forms of the barrier hold, read-only: shipped `Named`/`NamedArrive` `count` is stated as a count of arriving threads with a trap on disagreement, and every held form is listed. `docs/design-float-collective-nan.md` records the NaN and signed-zero rules of the float `Max`/`Min`/`Sum` collectives, the per-target measurement duty (vulkane#189), the conformance vector, and that `MaxNum`/`MinNum` are not admitted. No code change.

---

## `0.63.10` — docs, the tile and schedule plan section 9 (G-T2/G-T3 gate text), the T2 transpose hold, ROADMAP U69 to U71, a cute row 43 correction

No code change.

---

## `0.63.9` — a sub-byte (`I4`, `U4`) `Store` into a `Private` allocation is allowed (ROADMAP U9b, the narrow rule for MMA fragments of 4-bit elements)

`check_kernel` refused every `Store` of a sub-byte element (the U9b ruling of 2026-11-05: a read-modify-write of a byte two threads share). That reason does not reach a `Private` allocation, which is one thread's own storage, so a `Store` of an `I4` or `U4` into a `Place::Alloc` of a `Private` allocation now passes, and the oracle writes the nibble without disturbing its neighbour. A `Store` into a `Shared` allocation or a global buffer stays refused (`TypeMismatch`, "outside a Private allocation"; the text still says such buffers are read-only in kernels). This is what an `MmaAtom` fragment of 4-bit elements needs to run in the oracle. Additive: a refusal loosened, nothing else changes. Verified by `tests/kernel_subbyte_private_store.rs` (wrapping, and the neighbour in the same byte undisturbed, for `I4` and `U4`; the `Shared` refusal as the control).

---

## `0.63.8` — docs: review records

Documentation only; no code change.

## `0.63.7` — C-recipes for Triton rows 2, 13 and 26 (tests only)

New `crates/unpopped/tests/kernel_c_recipes_triton.rs` (7 tests, all PASS): Triton row 2 (block tensors: `arange`, `full`, `flip`, `cat` of a half with a flipped half, `interleave`/`join`, `split`), row 13 (`tl.gather` over a register tile: a `Private` array of 8 read at a computed index, per row) and row 26 (`tl.swizzle2d` on a 6x4 grid with group size 4, including the shortened last group, checked to be a permutation). Each is layout and index arithmetic over `Shared`/`Private` allocations: no statement, no `Tile` allocation, no tile-granular operation. Each has a hand-written reference and a mutant that changes a value (not a trap): no flip, a cat that does not flip, swapped interleave operands, odd-first split, an arange from 1, an index read one column late, a last group that is not shortened. Rows 10 to 12 (descriptors, TMA) are not recipes. No source change.

---

## `0.63.6` — layout algebra composition bounds tests (tests only)

New `crates/unpopped-vocab/tests/layout_algebra_composition_bounds.rs`: exhaustive over `A = e:d` and `B = t:s` (extent 1..=12, stride 1..=3; extent 1..=14, stride 1..=14), a composition whose right operand stays inside `A`'s extent is accepted, reads the right element, and stays in `A`'s image. A right operand that reaches past `size(A)` is never refused: it reads `A` extended at its last stride and addresses offsets `A` does not hold (`1:1 o 2:1` reaches offset 1 of a one-element operand). That is pinned as behaviour by a test, not endorsed as safe and not fixed; the unpopped lane ruled 2026-11-28 that composition keeps the CuTe reading (the left's last mode extended) and that unpopped-leaves adds an additive checked composition refusing a right operand past `size(A)`; this pin stays as behaviour and the checked function joins the sweep when it merges. The checker runs against the real operation and a broken one (ignores `A`'s stride) and must fail on the broken one. No source change.

---

## `0.63.5` — a kernel that declares `F6E2M3` or `F6E3M2` is refused by name (the oracle panicked on it, since 0.34.3); the `DtypeNotComputed` set stated once and pinned

The rustdoc of `KernelError::DtypeNotComputed` and `types::is_union_batch1`, the header of `tests/union_batch1_dtypes.rs` and `docs/design-union-batch1-consumer.md` still said all seven union-batch-1 dtypes are declined; since 0.61.3 (E2) `check_kernel` computes `I128`, `U128`, `I256` and `U256` (reported by bonefish and vulkane). The text now states the real set, and a new test, `the_declined_set_is_exactly_f128_and_the_two_fp8_rows`, pins it so a change to the set flips a test. `docs/emitter-migration-b1.md` gains a 0.62 note: an emitter that does not lower a wide integer must refuse it by name before emitting, and the carry-flag emit hold stands. No behaviour change.

Found by `unpopped-mma`'s probe: `check_kernel` admitted a kernel-layer program that declares an `F6E2M3` or `F6E3M2` allocation, parameter or local (for example a `Private` allocation with a `Store` of a `ClampFinite` cast and a `Load`), and the oracle PANICKED ("oracle: unsupported dtype F6E2M3 (v1)": it had no storage arm for a 6-bit element). **First affected version: 0.34.3 (measured 2026-11-27 by running the same probe on the tags 0.34.3, 0.40.0 and 0.56.1; 0.34.3 is the first tag that has `check_kernel` and allocations, and the F6 rows predate it), and every release since up to and including 0.63.3.** Scope: only kernel-layer programs that declare an F6 allocation, parameter or local; plan-layer MX element use is unaffected. A crash, not memory unsafety and not a wrong result. An oracle never panics on a kernel the checker accepted, so `check_kernel` now declines the two 6-bit floats by name wherever a kernel declares one with `KernelError::DtypeNotComputed { dtype }`, until the oracle holds a 6-bit element (packed or one per byte is a design point). `F4E2M1` was affected the same way before its own fix (probed: it panics at 0.34.3, 0.40.0, 0.56.1 and 0.57.0 and runs at 0.58.0, the adjacent tag, so its fix first shipped in 0.58.0; `git log -S` on its `elem_size` arm finds #403, the U8c stack) and on current main it runs. A `Cast` into an MX element needs `Saturation::ClampFinite`, else `IllegalCast`. A refusal added where a panic was: no API change. Red first: the new test failed on `main` with the allocation admitted.

---

## `0.63.4` — layout algebra bounds tests (tests only)

New `crates/unpopped-vocab/tests/layout_algebra_bounds.rs`: exhaustive over extents 1..=24, tiles 1..=8 and dividend strides, an accepted `zipped_divide` or `local_tile` reads every coordinate below the dividend's extent at the right offset and in bounds, and the coordinates that leave the extent are exactly the padding of a tile that does not divide it (`i + t*j >= e`), which only an inexact tiling has. Each checker runs against the real operation and a broken one (a tile one short, a tile number one late) and must fail on the broken one. One test pins a finding, not a fix (the unpopped lane decides whether it is a defect): a 4-tile over a 6-element extent is accepted and its last coordinate addresses offset 7 of 6, so a consumer must predicate; it flips deliberately if the vocab ever refuses or clamps a residue tiling. No source change.

---

## `0.63.3` — S2, `KernelFn::schedule`, the carrier for a `ScheduleSpec`, and cpu-c's decline by name

`KernelFn` gains `schedule: Option<Box<ScheduleSpec>>` (serde default, omitted when `None`) and `with_schedule(spec)`. `KernelFn` is `non_exhaustive`, so this is additive: a document without the field loads with `None`, and `KernelError::Schedule(ScheduleError)` (`non_exhaustive`) is the new case `check_kernel` gives when `check_schedule` refuses the spec. A schedule says how a kernel is run, never what it computes, so the oracle ignores it. The rule from `docs/design-tile-and-schedule-plan.md`: an emitter honours every field a spec sets or declines it by name, never silently ignoring one. `unpopped-cpu-c` honours none: a kernel (or a module function) that sets a field is declined with an error that names it (`tile`, `warp tile`, `instruction tile`, `stage count`, `shared-memory carveout`, `work division`, `epilogue schedule`, `cluster shape`); an empty `ScheduleSpec::default()` lowers.

The carrier gives `WorkDivision::StreamK` and `Persistent` no meaning beyond their names, and no emitter divides work by them: the stream-K division and work-request/cluster-launch-control holds of the private review record (G-S2) are untouched. Verified by `tests/kernel_schedule_carrier.rs` (`check_kernel` agrees with `check_schedule` on every schedule fixture, the oracle ignores a fully set schedule, the serde default) and cpu-c's `kernel_schedule_declines.rs` (each field alone is declined under its own name, a module function too, with controls that lower). `Fixture` carries a reasoned `large_enum_variant` allow: `KernelFn` grew by one pointer.

---

## `0.63.2` — `launch_cases` second slice: strided/offset/flipped/broadcast input views and launch geometry (additive)

`unpopped::launch_cases()` gains seven cases, appended after the four existing ones (no existing case, name or public signature changes). Three read an input through a view: `view_transposed_i32` (column-major storage), `view_pitched_i32` (row pitch 8 with a base offset on each input) and `view_flipped_broadcast_i32` (a negative stride against a stride-0 row broadcast). Four fix launch geometry: `launch_odd_block_u32` (block 3, grid 5), `launch_idle_threads_u32` (more threads than elements), `launch_single_thread_i32`, and `launch_subgroup_range_f32` (a launch that requires a subgroup size in 8..=32). Integers are compared exactly; the one `F32` case is a single operation, so 0 ULPs. Each case is checked and run by the oracle; a unit test reads the view cases densely (strides and base offset ignored) and requires the output to change, so an emitter that ignores a view is caught. `unpopped-cpu-c`'s `launch_cases_agree` runs all eleven against the compiled C and passes. Tests and corpus data only; no new `Stmt`, `Place` or field.

---

## `0.63.1` — docs, the 0.63.0 migration text: wide integers accepted since 0.61.3, the Numerics literal (U37), the union-batch-1 note reconciled

`docs/emitter-migration-b1.md` gains a 0.62 note (`check_kernel` accepts `I128`, `U128`, `I256`, `U256` since 0.61.3, so an emitter that does not lower them must refuse by name before emitting, and the carry-flag emit hold stands) and a U37 section (how a `Numerics` struct literal moves: end it with `..Numerics::default()`; find them with `git grep -n 'Numerics {'`; what `ApproxSpelling` means for a CUDA emitter). `docs/design-union-batch1-consumer.md` states the real set `check_kernel` declines (`F128`, `F8E3M4`, `F8UE4M3`). No code change.

---

## `0.63.0` — **BREAKING**: U37, `Numerics::spelling`, the exact-spelling hint on an approximate node

`Numerics` gains `spelling: Option<ApproxSpelling>` (serde default, omitted when `None`), so a struct literal `Numerics { .. }` without `..Numerics::default()` stops compiling (`Numerics` is not `non_exhaustive`; `Numerics::default()` and the `Expr::rounded/ftz/approx` builders are unchanged). `ApproxSpelling` (`non_exhaustive`: `Expf`, `Exp10f`, `Log2f`, `Logf`, `Log10f`, `Fdividef`, each with `token()` and the `op()` it annotates) names the CUDA fast-math intrinsic a lifted node came from: the C-family walker lifts `__expf(x)` to `ex2.approx(x * log2 e)` and so lost the token, which a CUDA re-emit could not reproduce. The walker now sets it; the `asm` lift (`ex2.approx` written out) and every hand-built node carry `None`.

The hint is not a meaning: the oracle, the plan gate and every rule but one ignore it. The one rule: `check_kernel` refuses a spelling on a node that is not `approx` or whose operation is not the intrinsic's (`TypeError::IllegalQualifier`). A re-emit prints the token only for a node whose operand and surrounding scale are exactly the walker's; otherwise it prints the exact function or the sequence. `__sinf`, `__cosf`, `__tanf` and `__powf` still decline (no approximate form in the IR). Verified by `tests/numerics_spelling.rs` (admitted and refused with controls, every spelling's operation takes `approx`, serde and the pre-field document) and the convert test `each_intrinsic_names_itself_on_its_approx_node`.

---

## `0.62.4` — C-recipes batch 2: CuTe 3/15/17/30/40/66, ThunderKittens 1/2/3/5/39, Slang 25/26 (tests only)

`tests/kernel_c_recipes_tiles.rs` and `tests/kernel_c_recipes_tiled.rs` run register tiles and layout swaps, register and shared vectors, a fragment-layout tile move, a hierarchical-layout tensor, runtime-extent views, a swizzled and a tiled shared atom, a `TiledMma` as thread-value layouts (with a permutation tiler), `autovec_copy`/`fill`/`clear`/`axpby`, cooperative-matrix map/transpose/reduce and the three clamp modes on the oracle as index arithmetic over `Shared` and `Private` allocations, with no view statement. Each has a hand-written reference and a value-changing mutant. One finding is recorded as a test: a dynamic (runtime) mode cannot be stated in the static `Layout` algebra.

---

## `0.62.3` — C-recipes for CuTe 22-27/31/47 and ThunderKittens 6/38 (tests only)

`tests/kernel_c_recipes.rs`: slice, `local_tile`, `local_partition`, TV-layout composition, `partition_A/B/C`, a layout-driven GEMM, `partition_S/D` with `retile`, identity-tensor predication, subtile views and `swap_layout` run on the oracle as index arithmetic (`unpopped-vocab` layouts evaluated as `/ % * +`) over `Shared` allocations carrying a T1 layout, with no view statement. Each result is compared with a hand-written element formula and has a value-changing mutant. Two findings are recorded by name: `local_tile` does not refuse a non-dividing tile (the last tile leaves the extent), and an opaque `Tile` allocation has no element to index (checker `KernelError::Tile`).

---

## `0.62.2` — additive: NVIDIA mma.sync f64 atoms m16n8k4, m16n8k8, m16n8k16 (U7 theme 3)

Three `MmaAtom` constructors as data (`mma_f64.rs`): `nvidia_m16n8k4_f64_f64`, `nvidia_m16n8k8_f64_f64`, `nvidia_m16n8k16_f64_f64`. Layouts from the public PTX ISA 9.5 (sections 9.7.16.5.6, .7, .8; pages in the module doc) and CUTLASS `mma_traits_sm90.hpp` (`main` 5c179ede). `m16n8k16` is checked against PTX Figures 83 (A, pp. 564-565), 85 (B, p. 566) and 86 (C, p. 567); the A column formula continues across a page break (col = 2i + tig for even i, 2i - 2 + tig for odd i). `tests/mma_atoms_f64.rs` checks each against `(row, col)` formulas and runs it in the oracle. No `Stmt`, `ScalarExpr` or `ElementKind` change.

---

## `0.62.1` — additive: NVIDIA mma.sync m16n8k32 u8, mixed s8/u8 and fp8 atoms (U7 theme 3)

Seven `MmaAtom` constructors as data (`mma_sm80_8bit.rs`): `nvidia_m16n8k32_{u8,s8_u8,u8_s8}_s32` and `nvidia_m16n8k32_{e4m3,e5m2,e4m3_e5m2,e5m2_e4m3}_f32`, four of them with `A != B` in type. Layout read from the public PTX ISA 9.5 section 9.7.16.5.10 (pp. 572-576) and cross-checked against CUTLASS `mma_traits_sm80.hpp` and `mma_traits_sm89.hpp` (`main` 5c179ede). `tests/mma_atoms_8bit.rs` checks each against `(row, col)` formulas and runs it in the oracle; fp8 values are lattice fractions per format. No `Stmt`, `ScalarExpr` or `ElementKind` change.

---

## `0.62.0` — **BREAKING**: T2, opaque matrix tiles (`MemorySpace::Tile`, `Stmt::TileLoad`/`TileMma`/`TileFill`/`TileStore`)

`Stmt` gains four variants and `MemorySpace` a fifth case, so an exhaustive `match` on `Stmt` stops compiling (`MemorySpace` is `non_exhaustive`: a wildcard arm hides `Tile`, so every emitter states a decline for it; `docs/emitter-migration-b1.md`). `AllocDecl` gains `tile: Option<TileShape>` (serde default, omitted when `None`; `AllocDecl::tile(name, elem, rows, cols)` builds a tile) and `KernelError::Tile { alloc, why }` names each rule.

A tile is `rows x cols` elements (`F16`, `Bf16`, `F32`, `F64`) that no ordinary access reaches; the program cannot name an element. `TileLoad`/`TileStore` move a tile to and from a `Shared` allocation place or a one-index buffer place with a row stride and an origin; `TileFill` sets every element; `TileMma` is `D = A.B + C` with `(m x k)(k x n) + (m x n)`, the products exact, summed in ascending `k` and rounded once to the accumulator (`F32`, or `F64` over `F64`), the contract of `Stmt::Mma`. All four are reached in uniform control (a divergent one is `BarrierDivergent`). The oracle keeps a tile like a `Private` array that every lane fills identically, and the subgroup's first lane performs a `TileStore`, so the race log sees one writer. There is no `transpose` option and no transpose statement, and no `satf` flag. cpu-c declines a `Tile` allocation and each statement by name.

Verified by `tests/kernel_tile.rs` (a rectangular product with an origin and a row stride against a hand-written one, an in-place accumulate, the uninitialised tile, each checker rule with an accepted control, divergent control, serde) and cpu-c's `kernel_tile_declines.rs`; the four fixtures are in `fixtures.rs`; 5 seeded mutants caught.

---

## `0.61.13` — E3, a software IEEE binary128 (`soft_f128::F128`), not yet wired into the oracle

Adds `unpopped::soft_f128::F128` (a `u128` bit pattern): add, sub, mul and div each rounded once to nearest even from the exact result (the division remainder is folded in as a sticky bit), `partial_cmp`, `from_f64`/`to_f64`, `from_w256` (integer conversion with one rounding), NaN/infinity/zero/subnormal handling, and `W256::bit_length`. It uses integer words, not double-double. Additive: new module, no existing public item changes. The oracle does not use it yet (a later slice wires `F128` kernels); fma and sqrt follow. Verified by 8 tests including a random f64 cross-check of the four operations and a division tie-breaking test, and 7 seeded mutants caught.

---

## `0.61.12` — additive: NVIDIA mma.sync atoms m16n8k8 f16/bf16, m16n8k4 tf32, m8n8k4 f64 (U7 theme 3)

Four `MmaAtom` constructors as data (`mma_sm80.rs`): `nvidia_m16n8k8_{f16,bf16}_f32`, `nvidia_m16n8k4_tf32_f32` (carries the tf32 flag) and `nvidia_m8n8k4_f64_f64`. Layouts read from the public PTX ISA 9.5 (sections 9.7.16.5.7, 9.7.16.5.6, 9.7.16.5.2; pages in the module doc) and cross-checked against CUTLASS `mma_traits_sm80.hpp` (`main` 5c179ede). `tests/mma_atoms_sm80.rs` checks each against `(row, col)` formulas from the PTX text and runs it in the oracle. `wmma` shapes are not built: PTX 9.7.16.4.1 leaves the wmma fragment layout unspecified. No `Stmt`, `ScalarExpr` or `ElementKind` change.

---

## `0.61.11` — T1, a layout and a swizzle on an allocation (`AllocDecl::layout`, `align_bytes`)

`AllocDecl` gains `layout: Option<AllocLayout>` and `align_bytes: Option<u32>` (both `serde(default)`, omitted when `None`; `AllocDecl::new` is unchanged, `with_layout` and `with_align_bytes` set them). An `AllocLayout` is a `unpopped_vocab::layout_algebra::Layout` and an optional byte-address `Swizzle` (the PTX form, `swz(3,4,3)` for the 128-byte mode), written as one canonical string: `(8,8):(1,8)` or `swz(2,2,3)((8,8):(1,8))`.

`check_kernel` gains `KernelError::AllocLayout { alloc, why }` for the rules of `docs/design-swizzled-allocation.md` section 3: a layout only on a `Shared` allocation with a `Static` extent equal to its size; every offset below the extent; no two logical indices sharing an offset (enumerated up to 4 Mi elements); a swizzle whose base is at or above the element width and whose period divides the extent; a swizzled allocation with an `align_bytes` that is a multiple of the period; `align_bytes` a power of two.

The oracle maps a `Place::Alloc` index to the physical element (`layout`, then the swizzle read over elements); the access, the race log, the initialised flags and the async queue all key on the physical element, so a layout permutes storage and changes no result of a kernel that uses `Place::Alloc`. `Place::AllocRaw` names physical bytes, so it sees the permutation (logical index `0x80` of `swz(3,4,3)(1024:1)` over `U8` lands at byte `0x90`). cpu-c declines a layout or an alignment by name.

Additive: `AllocDecl` is `non_exhaustive`, `KernelError` is `non_exhaustive`, a document without the fields loads with `None`. No new statement, so no patent hold is touched. Verified by `tests/kernel_alloc_layout.rs` (permutation invariance over four layouts with and without a swizzle, the hand-worked `AllocRaw` byte, each rule with its accepted control, the serde round trip and the pre-field document) and cpu-c's `kernel_alloc_layout_declines.rs`.

---

## `0.61.10` — tests: device-scope semaphore probe (survey row 9)

Pins what the oracle does with an `AtomicCas(Acquire, Device)` spin across blocks: a producer in the earlier block completes (`out[0]=42`); a consumer in the earlier block is `CrossBlockWait`; an unreleased spin is `CrossBlockWait` while a block remains and `StepLimit` when the spinner is the last block. Weakening Acquire to Relaxed turns the completing case into `DataRace` and the waiting case into `StepLimit`. Tests only, no source change; verified by `cargo test -p unpopped --test kernel_device_semaphore`.

`kernel_gemm_mixed_dtype`: `D(I32) = acc + Cast(C(I16))`, operands `I8` widened to `I16` for the product and to `I32` for the sum, built from ordinary ops only (KISS 771 Q3: no `c` role hint). Oracle-compared against a host loop; three type mutants (product narrowed to `I8`, sum kept in `I16`, addend dropped) each change the value on `-128 * -128` data.

— lane: unpopped-conformance

`kernel_int_where`: the index-masking idiom as an integer `Select` in the oracle, the condition a loaded `U8` mask tested `!= 0` (values 1, 2, 255) or a comparison; host-loop reference; swapped arms change the value at every width. Tests only.

— lane: unpopped-conformance

`kernel_wide_int_idioms`: the widening multiply, an `I128` accumulator over `I64` products, and the `U128` x `U128` -> `U256` product, each a kernel of ordinary ops compared with Rust's `u128`/`i128` or an independent 32-bit-limb schoolbook; each has a one-width-too-small mutant that changes the value. Oracle only; no carry-chain lowering. Stacked on `lane/e2-wide-int-r3`.

— lane: unpopped-conformance

---

## `0.61.9` — the oracle decodes an `F8E8M0` MX block scale (CUDA audit row 60)

The oracle reads an `F8E8M0` buffer as the scale `2^(code - 127)` with `0xFF` as NaN (no zero, no infinity), through `cast_ref::decode_e8m0` and an arm in `raw_to_f64`; `types::elem_size` gives it its storage width, one byte. It is still a scale type, never a compute dtype: the plan gate refuses it as one. Sources: OCP Microscaling Formats (MX) Specification v1.0 (section number not re-read) and the ONNX float8 note's E8M0 table. Additive: no signature or IR change.

Added `Layout::{inner_partition, outer_partition, local_tile, local_partition, retile}` in `unpopped-vocab::layout_algebra`: the tile of a `zipped_divide` at a rest coordinate, the strided share at a tile coordinate (a thread), and a rank-changing reshape (`self` composed with the column-major layout of the target; refused when the sizes differ or the modes do not align). Pure functions: no IR, no statement, no view. Groupings worked from the definitions of `zipped_divide` and `slice`, UNVERIFIED against `cute/tensor_impl.hpp`.

---

## `0.61.8` — `CollectiveKind::MatchAny` (PTX `match.any.sync`)

Added `CollectiveKind::MatchAny`: each lane gets a `U32` mask of the subgroup lanes whose value has the same bits as its own (a float compares by bit pattern). Subgroup only, at most 32 lanes (a Block is refused by name, a larger scope is a typed oracle trap). Source: PTX ISA `match.any.sync`; CUDA `__match_any_sync`. `CollectiveKind` is `#[non_exhaustive]`, so additive. Pinned by `match_any_gives_each_lane_the_mask_of_lanes_with_the_same_bits` and the cpu-c differential `match_any_agrees_on_integers_and_on_float_bit_patterns`.

---

## `0.61.7` — docs: review records

Documentation only; no code change.

## `0.61.6` — fix, the kernel oracle's integer `Mul` and the collective `Prod` wrap at 64 bits instead of overflowing `i128`

The kernel oracle multiplied two integers with a plain `i128` `*` before wrapping to the type: `u64::MAX * u64::MAX` (about 2^128) exceeds `i128::MAX` and panicked with "attempt to multiply with overflow" in a debug build (a release build wrapped to the right value). Two sites, both now `wrapping_mul` before the wrap: `Mul` in `kernel_eval::eval_int` and `ReduceOp::Prod` in `kernel_collective::combine` (a four-lane `u64::MAX` product passes `(2^64 - 1)^2`). Found by unpopped-conformance; the same-shaped sums cannot overflow (two 64-bit values add inside `i128`).

Audit of `oracle/**` for plain `+`, `-`, `*` on `i128` values: the plan paths already use `wrapping_add`/`wrapping_mul` (`plan_window.rs`, `plan_contract.rs`, `expr_eval::arith`, which is the positive control that the search finds the safe form); the MMA and accumulation-policy sums multiply at most 32-bit operands. No other site found.

Verified: `tests/kernel_int_mul_wraps.rs` panicked at both sites before the fix (red first) and passes after; the `Mul` test covers `u64::MAX * u64::MAX` (1 modulo 2^64), `u64::MAX * 2`, `2^63 * 2` and `i64::MIN * i64::MIN`.

---

## `0.61.5` — Shared-memory size check (`kernel_interface::{shared_bytes, check_shared_size}`)

Added `shared_bytes(kernel, dynamic_counts)`, the sum of `count * element size` over the kernel's `Shared` allocations (dynamic ones at the launch's counts, in `KernelInterface::dynamic_shared` order), and `check_shared_size(kernel, dynamic_counts, target)`, which compares it with `TargetCapabilities::max_shared_mem_per_block` (the opt-in maximum; the 48 KiB default, the per-SM figure and reserved system shared memory are not modelled). A sub-byte or unsized element, a missing dynamic count and an overflow are errors (`SharedSizeError`), not a zero. Additive: new functions and a `non_exhaustive` error enum. Source of the limit: the existing `cuda_capabilities` table. Union audit CUDA row 95.

---

## `0.61.4` — docs: review records

Documentation only; no code change.

## `0.61.3` — E2, the wide integers `I128`, `U128`, `I256`, `U256` are computed by the kernel oracle

A kernel may now declare, load, store, compute on and convert the four wide integer dtypes (`check_kernel` no longer refuses them with `DtypeNotComputed`; `F128`, `F8E3M4` and `F8UE4M3` still are). The oracle holds one on a 256-bit two's-complement word (`wide_int::W256`, new, with wrapping add/sub/mul, shifts, compare, clamp, and div/rem) and `Val::Wide`.

Rules are the narrow ones of `docs/int-div-shift-semantics.md` at the wide width: arithmetic wraps at the dtype's width, `Div` is total (a zero divisor gives the dividend, signed `MIN / -1` gives `MIN`), a shift count is read as unsigned bits modulo the width, ordering and the six comparisons read the dtype's signedness, and a `Cast` between a wide and any narrow integer wraps or clamps. A float or sub-byte endpoint of a wide `Cast` is refused by name (`IllegalCast`), and a plan never types a wide value (`types::is_wide_int`, `types::is_kernel_int`).

Additive: no public enum or struct gained a variant or field. cpu-c declines a wide kernel by name (`tests/kernel_wide_int_declines.rs`); no emitter lowers a wide add, and the oracle's 256-bit carry is computed from native `u64` limb sums, not a carry-flag instruction chain.

Verified: `tests/kernel_wide_int.rs` runs the 128-bit types against Rust's own `i128`/`u128` operators and the 256-bit types against an independent `(hi, lo)` model plus hand-pinned products and quotients, over operand sets including 0, 1, all-ones, the sign bit alone and patterns crossing the 128-bit boundary; `W256` and the oracle operations carry their own unit tests and seeded-mutation checks. Found and fixed on the way: a 16-byte scratch buffer in the same-value store test overflowed on a 256-bit element.

---

## `0.61.2` — documented panics of the c-family unary spellers on integer bit operations

`cfamily::unary_f32` and `unary_f64` now document, under `# Panics`, that `UnaryOp::Popc`, `Clz` and `Brev` panic (message "c-family lowering: {op:?} is an integer bit operation, refused by the typing gate"), and that type checking refuses them first (`TypeError::IntegerOnlyOperand`). Tests pin the message. No signature or behaviour change.

---

## `0.61.1` — F64 unary ULP tier (`ulp_bound_measured_for`, ROADMAP U42)

Added `contract::ulp_bound_measured_for(e, key, measured, dtype)`; `ulp_bound` and `ulp_bound_measured` keep their signatures and the `f32` table. At `F64` each unary op is rated `max(CUDA f32 count, the vendor double-precision bound)`, and `oracle::required_fidelity` now passes the plan dtype, so the one op whose double bound is larger than its `f32` count, `erfc` (4 to 5), is no longer under-stated in an F64 band (`rel = (steps + 2*5) * 2^-53`). Every other op is unchanged at `F32` and `F64`: no tightening, because the vendor says its bounds are "not guaranteed"; `lgamma` keeps 6.

Source: NVIDIA CUDA Programming Guide v13.5, "Mathematical Functions" appendix, tables 54-58 and 62, page dated 2026-10-31. **Provenance:** the 20 rows other than erf, erfc, lgamma and rsqrt were relayed by a fetch subagent from the page's raw text, not read first-hand; `erf`, `erfc`, `lgamma` and `rsqrt` were re-read verbatim, and the one value that changes, `erfc` (5 ULP), is among those first-hand rows. Pinned by `ulp_f64_tier.rs` (every op at both dtypes; the F64 and F32 fidelity band of `erfc`).

---

## `0.61.0` — **BREAKING**: `UnaryOp::Popc`, `Clz`, `Brev` (integer bit operations)

Added three variants to the exhaustive public enum `UnaryOp`: `Popc` (population count), `Clz` (leading zeros, `w` for zero) and `Brev` (bit reversal), integer-only, defined at the operand's own width (its `w`-bit two's-complement pattern) with the operand's type as the result (PTX ISA `popc`/`clz`/`brev`, CUDA `__popc`/`__clz`/`__brev`). **Breaking** for any downstream exhaustive `match` on `UnaryOp`; `UnaryOp::is_bit_op` names the three, and `TypeError::IntegerOnlyOperand` refuses one on a float or in a plan body. The kernel oracle evaluates them at every integer width (I8..U64); the plan gate admits no `UnaryOp` at an integer dtype and cpu_c declines them by name. In-repo exhaustive sites (cfamily, contract, optimize, pattern, recipe, scalar_ops) rate them exact, never fold them, and map no KISS-Ops token. Pinned by `kernel_bit_ops.rs` (per-bit reference at every width, 0 and all-ones) and `kernel_bit_op_declines.rs`.

---

## `0.60.35` — test, float Max/Min/Sum collectives over 32 lanes with NaN, signed zero and infinities

`kernel_collective_float_nan.rs`: F32 `Reduce` Max, Min and Sum over a 32-lane subgroup against hand-written vectors (NaN propagates, a zero tie keeps the first lane's sign, +inf plus -inf is NaN, Sum is the lane-order left fold); a NaN-ignoring Max/Min, a tie to the last lane and a reversed or pairwise Sum fail the vectors by value. Rule read from the oracle code; the design note matches it. Tests only.

`kernel_subtile_causal_mask.rs`: one subgroup zeroes the upper triangle of a 16 x 8 tile held in the m16n8 accumulator fragment layout, checked against Rust's lower triangle; a strict-triangle and a missing-upper-half-offset mutant change values. Tests and docs only.

---

## `0.60.34` — test, wave count-bits idioms (survey row 46) and survey batch 3

`kernel_wave_count_bits.rs`: WaveActiveCountBits as a subgroup Reduce(Sum) and WavePrefixCountBits as an exclusive Scan(Sum) over a predicate, checked by hand-written arrays and against a Ballot mask; an inclusive-scan and a Max mutant change a lane by value. Also survey batch 3 (6 rows) in the verification doc. Tests and docs only.

`kernel_simd_shuffle_fill.rs`: simd_shuffle_and_fill_up/down and simd_shuffle_rotate_up/down built from two Shuffle collectives and a Select, against hand-written arrays from the Metal 4.1 spec example; a fill that ignores its filling fails by value. Survey batch 4 (8 Metal rows) in the verification doc. Tests and docs only.

---

## `0.60.33` — test, 64-bit integer atomics (survey row 50)

`kernel_atomic_wide.rs`: twelve threads apply each integer `AtomicRmw` op with an operand above 2^32 to an `I64` and a `U64` cell; expected cells come from Rust operators, and a narrowed-operand and a wrong-op mutant change the cell by value. Adds the survey batch 1 and 2 verification doc. Tests and docs only.

Read 10 rows of the idiom-gap table from their primary pages (CuTe DSL 4.7.0, TileLang 0.1.16, HLSL SM 6.0/6.5) and triaged them: 4 already covered on main (rows 2-redux, 28, 29, 45), 1 expressible and unbuilt (46 count-bits), 7 leaf candidates, 1 held, 1 stale (row 2 uniform vote, closed by #453). Docs only; no code changed.

---

## `0.60.32` — Added

Conformance test for the structure key of a rank-3 batched contraction (CuTe survey row 39, key half; the value half is `kiss_ref_diff::batched_matmul_oracle_eq_kiss_ref`): `unpopped-vocab`'s `derive_structure_key_token` is asserted against the tokens KISS's own corpus carries for `f16 [64, 8, 512] . f16 [64, 512, 4096] -> f16 [64, 8, 4096]` on `cuda:sm89` (`sk8|ctr|f16|cuda:sm89|ix32|grid|r3|...|ctlm/d16/bs/f16/f16/f16/st`), with its controls: no declared batch axis gives no batch coordinate, a declared extent-1 batch is `bt`, rank 4 keys the class of the PRODUCT of the batch extents (`bm` for 4 x 64), and an out-of-range, repeated or contraction-overlapping batch axis is declined by name (`BatchAxisOutOfRange`, `BatchAxisDuplicate`, `BatchAxisOverlapsContractionRole`). The expected tokens were reported by the KISS lane (KISS `origin/main` 8828b194, KISS-CLASSIFY-6.6-0023) and are UNVERIFIED by this lane against the JSON corpus or the spec text, which were not read; two of KISS's five declines (`NotInOutput`, `NonPositiveExtent`) are not built. No source mutation was run: the derivation is the primary's `crates/*/src`, which this lane does not edit.

— lane: unpopped-conformance

---

## `0.60.31` — Fixed

Oracle: a named barrier (`bar.sync` / `bar.arrive`) no longer orders a waiter after what a thread did in a LATER phase. The oracle runs the threads of a block one after another and a woken waiter took its acquire when it next ran, by which time a thread that had already run on into the next phase had left a release on the same barrier key; the waiter absorbed that release too, so an unordered read and write between two threads (a Hillis-Steele scan with the sync between a step's read and write removed, found by the conformance lane in #457) ran to completion with wrong values and no `DataRace`. Releases are now left on the key of the phase they arrive in and a waiter acquires only the phase it waited in (the records of phase `p - 2` are dropped when phase `p` opens). **Consumer effect, plainly: a kernel whose named-barrier phases raced now traps `KernelTrap::DataRace` from `run_launch` (and every entry that reaches it); previously it ran to completion with wrong values. If a differential test newly traps `DataRace`, the KERNEL was racy: fix the kernel, not the oracle.** Verified: `tests/kernel_named_barrier_race.rs` (a warp-wide neighbour add; the synced kernel runs, the kernel without the mid sync is a `DataRace`; without this change the second one returns `Ok` with wrong values), the #457 Hillis-Steele mutant `NoSecondSync` now traps, its unmutated scan still passes, and the 208 existing test binaries of `cargo test -p unpopped` pass.

— lane: unpopped

---

## `0.60.30` — `AtomicOp::Inc`/`Dec` (CUDA `atomicInc`/`atomicDec`)

Added `AtomicOp::Inc` (`old >= v ? 0 : old + 1`) and `Dec` (`(old == 0 || old > v) ? v : old - 1`), `U32` only (the checker refuses other elements by name): CUDA C++ Programming Guide `atomicInc`/`atomicDec`, PTX ISA `atom.inc.u32`/`atom.dec.u32`. Oracle, cpu-c and the CUDA walker (`atomicInc`/`atomicDec`) spell them. Pinned by `kernel_atomic_incdec.rs` (an independent loop from the CUDA definition) and the cpu-c differential `the_wrapping_inc_and_dec_agree`.

---

## `0.60.29` — Added

Kernel-layer conformance kernels for two integer idioms from other kernel languages' public docs, built from leaves already on main (rows 20 and 28 of `docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`): a 32 x 32 to 64-bit carry-less (GF(2)) multiply (Triton `tl.clmul`) and a four-lane signed byte dot product with accumulate (CUDA `__dp4a`, TileLang `T.dp4a`). Each is compared on the oracle with a reference written independently (the carry-less product by coefficient parity rather than the kernel's shift-and-XOR loop; the dot product with Rust's `as i8` casts) over boundary corpora, with mutants (carries instead of XOR, an off-by-one shift, unsigned bytes, a dropped accumulator) that fail by value. Arithmetic semantics only: whether a target has one instruction for either is not modelled, and no new statement or operator was needed.

— lane: unpopped-conformance

Kernel-layer conformance kernel for a Hillis-Steele inclusive prefix sum in shared memory with one named barrier per 32-lane group (row 34 of `docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`, the ThunderKittens mamba2 gate-cumsum pattern): a block of 64 threads, group 0 on `bar.sync 1, 32` and group 1 on `bar.sync 2, 32`, five steps, two syncs per step. Compared on the oracle with a serial per-group prefix sum over small integers, a NaN corpus (the NaN reaches exactly the later lanes of its own group) and an all-negative corpus. Three mutants (the last step dropped, an off-by-one guard, the sync between a step's read and write dropped) fail by value. Finding, recorded not pinned: the missing-sync mutant ran to completion with wrong values rather than a `DataRace` trap. Block-scope named barriers only (arrive and wait together).

— lane: unpopped-conformance

Kernel-layer conformance kernel for Philox4x32-10, the counter-based generator behind Triton's `tl.rand` family and ThunderKittens' dropout (rows 22 and 33 of `docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`), built from leaves already on main (`U64` multiply, shifts, XOR). One thread per counter block; ten rounds with the published multipliers and key increments, written from memory of the algorithm. The oracle result is compared with an independently written reference (`u128` multiplies, an array rotated each round) over four counter and key blocks, and the three Random123 known answers recalled from memory (all-zero, all-ones, digits of pi) agree with both the reference and the kernel; that agreement is the only check of the constants, which stay UNVERIFIED against the paper or the library source. Mutants (nine rounds, swapped multipliers, an unbumped key) change every block. Arithmetic only; no statement or operator was added.

— lane: unpopped-conformance

Kernel-layer conformance kernels for HLSL's quad reads and wave queries, built from the shuffles and votes already on main (rows 18, 45 and 46 of `docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`): `QuadReadAcrossX/Y/Diagonal` (XOR masks 1, 2, 3), `QuadReadLaneAt` (an index shuffle to the quad's base plus the requested lane), `WaveReadLaneFirst` and `WaveActiveAllEqual` (an index-0 shuffle and a vote). Eight lanes in one subgroup (two quads) hold distinct boundary integers; each result is compared on the oracle with a reference written from the quad's definition (base and position), not from the masks. Mutants (the wrong X mask, a dropped quad base, `Any` for `All`) fail by value. Not modelled: which lane is first among inactive lanes (the whole subgroup participates), and a float all-equal over NaN.

— lane: unpopped-conformance

Kernel-layer conformance kernel for grouped block rasterization (row 31 of `docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`: the grouped ordering of Triton's public matmul tutorial, TileLang `T.use_swizzle`): a linear tile id is mapped to `(tile_m, tile_n)` over a 5 x 4 grid with groups of two rows, so the last group is clamped to one row. Integer index arithmetic only (divide, modulo as divide-multiply-subtract, `Min`); one thread per tile id. The oracle result is compared with a reference that enumerates the order by nested loops, and the mapping is checked to be a bijection that differs from row-major order. Mutants (no clamp of the last group, a modulo where a divide belongs) fail by value. It models the mapping only: no persistent loop, no scheduling, no work stealing, no division of a tile between blocks.

— lane: unpopped-conformance

---

## `0.60.28` — `VoteKind::Uniform` (PTX `vote.sync.uni`)

Added `VoteKind::Uniform`: `1` when every lane's predicate agrees, else `0` (PTX ISA `vote.sync.uni.pred`). The oracle and the cpu-c emitter spell it explicitly (both had a `_ =>` arm that would have read a new variant as `Ballot`); pinned by `votes_are_predicates_over_the_scope` and the cpu-c differential.

---

## `0.60.27` — Docs

`docs/ir-union-evidence/conformance-idiom-gaps-2026-11-27.md`: a 52-row table of idioms from Triton, TileLang, ThunderKittens, CuTe, Mojo, Slang, Metal and HLSL public docs that the conformance kernels do not yet express, each with its source URL, version or date read, the IR grep and its result, and a READ or UNVERIFIED status (pm-kernels task `more-rows`, the CireSnave 2026-11-11 union standard). Each gap is a candidate row for the primary, not a build; rows touching a standing patent hold (setmaxnreg, persistent scheduling, two-CTA pairing) are marked HELD, and texture rows are facts only. Docs only, no code changed.

— lane: unpopped-conformance

Kernel-layer conformance kernel for a two-stage full/empty `mbarrier` ring inside one block (CUTLASS survey row 88, the multi-stage ring the earlier rows lacked): a consumer thread and a producer thread pass six items through two shared slots, with `MbarInit`, `MbarArrive` and `MbarWait` as separate statements, wait parity flipping over three rounds, compared with `2 * x + 1` over ordinary, NaN and all-negative corpora. An off-by-one item counter fails by value; reading the slot being refilled (`DataRace`), a slot never released (`MbarrierDeadlock`) and a refill that skips its wait (`MbarrierDeadlock`) are pinned as typed traps. Scope: one block, no transaction count on any arrival, no cluster or device scope, no store fused with an arrive, no cross-SM roles. The tensor-map TMA stage of the row is not covered, so the row stays Partial.

— lane: unpopped-conformance

---

## `0.60.26` — Added

Kernel-layer conformance kernel for split-K convolution in the serial-reduction form (CUTLASS survey row 50): the channel reduction of a 1-D convolution is cut into four fixed slices, launch 1 writes one partial per slice (one block per slice) to a workspace, and launch 2 sums the partials in slice order. Oracle-compared against a plain convolution over ordinary, NaN and all-negative corpora; a slice that reads the wrong channels and a reduction that drops a slice are mutants that fail by value. The stream-K division of one tile between blocks, persistent scheduling and work-stealing are held and not modelled, so the row stays Partial.

— lane: unpopped-conformance

Kernel-layer conformance kernel for a swizzled shared-memory tile (CUTLASS survey row 66): an 8 x 8 transpose through a block-shared tile addressed with an XOR swizzle (`col ^ row`) around one block barrier, oracle-compared against a plain transpose over ordinary, NaN and all-negative corpora. Two mutants (a load that forgets the swizzle, a store with a narrowed mask) stay in range and race-free and fail by value. The swizzle is index arithmetic only. TMA-style hardware swizzle modes and bank-conflict counting are not covered, so the row stays Partial.

— lane: unpopped-conformance

---

## `0.60.25` — Added

Kernel-layer conformance kernel for nine-term `bf16` emulation of an `f32` GEMM (CUTLASS survey row 27): each operand is split into three `bf16` pieces, the nine products are accumulated in `f32`, and the oracle result is compared bit for bit against an independent reference that rounds to `bf16` by bit manipulation, over ordinary, NaN and all-negative corpora. A second test shows the emulation is within 1e-6 of the exact `f64` product where a plain `bf16` product is not. Three mutants (leading piece only, unchained residual, reversed pairing) fail by value. Finding: the oracle rounds a whole expression tree once, at the `Assign`, so the kernel emits one `Assign` per term to keep each add rounded to `f32`. Arithmetic only; no hardware atom, and no the review record entry names this row.

— lane: unpopped-conformance

Kernel-layer conformance kernel for GEMM over arbitrary strides (CUTLASS survey row 7, the `lda` and non-contiguous part): a row-major `A` padded to `lda = K + 3`, a column-major `B`, and a padded `C`, all addressed by logical coordinates with the strides on the argument views. The oracle result is compared against a reference over the logical matrices (ordinary, NaN, all-negative corpora), the poisoned storage outside the views is never read, and the output padding comes back untouched. Two mutants (swapped `B` index, shifted output row) fail by value. The misaligned-`Raw` trap half of the row is already covered by `kernel_raw_place.rs`; the TMA 16-byte stride rule is not covered here, so the row stays Partial.

— lane: unpopped-conformance

---

## `0.60.24` — Added

Kernel-layer conformance kernel for complex GEMM (CUTLASS survey rows 26 and 82): interleaved `(re, im)` `F32` operands, a four-multiply and a three-multiply (Gaussian) form, oracle-compared against an independent complex reference over ordinary, NaN and all-negative corpora, with a conjugated-operand and an imaginary-sign mutant that fail by value. There is no complex element kind, so the rows stay Partial for the dtype itself; the 3xTF32 emulation is not covered here.

— lane: unpopped-conformance

`crates/unpopped/tests/kernel_fp8_blockwise.rs` and `tests/support/fp8_blockwise.rs`: `out[m][n] = sum_kb sfa[m][kb] * sfb[n / 128][kb] * dot128(a[m], b[n])` with `A` scaled per row and per 128-block of `K` and `B` per 128 rows of `N` and 128-block of `K`, `F32` scales, promotion accumulation. Checker-valid and run on the oracle against a reference that decodes `E3M4` codes with its own formula; corpora ordinary, all-negative and a NaN code reaching exactly one output row; mutants (swapped K-block scales, a parity-chosen B scale block) fail by value. The operands are `F32` buffers holding FP8-representable values because the kernel layer does not compute an FP8 dtype yet (accepted by the primary as ROADMAP U68: `F8E3M4` buffers answer `DtypeNotComputed` by design until the Load/Store rows land, and `Fp8E4M3FN` and `Fp8E5M2` have no kernel `Cast`). Not covered: a real FP8 operand dtype, `E4M3FN`/`E5M2`, groupwise 128x1, the CUTLASS example's source (UNVERIFIED). The 4x-ratio hold does not apply (scalar loops).

---

## `0.60.23` — Fixed: the barrier-uniformity rule for ExecId::ClusterCtaId, ClusterDim and WarpgroupId (they were read as divergent)

`ClusterDim` is a launch constant (uniform, like `GridDim`); `ClusterCtaId` is the block's position in its cluster, uniform within a block like `ClusterCtaRank` (divergent only where the kernel holds a `Cluster` or `Device` barrier); `WarpgroupId` is the subgroup index divided by four, so it stays divergent across the subgroups of a block and is lane-uniform within one subgroup (a `Subgroup` collective under it is accepted). More permissive than 0.60.14, which read all three as divergent; admits kernels that were refused, not breaking.

---

## `0.60.22` — Added: block-scaled GEMM conformance kernel over the 512-byte scale-factor atom (CUTLASS survey row 22)

`crates/unpopped/tests/kernel_block_scaled.rs` and `tests/support/block_scaled.rs`: `out[m][n] = sum_kb sfa[m][kb] * sfb[n][kb] * dot(a[m], b[n])` over blocks of 16, with both scale matrices read through the 128-row by 4-column basic-block atom (offset `(r % 32) * 16 + (r / 32) * 4 + c`) by index arithmetic in the kernel. Checker-valid and run on the oracle against a reference from the logical scales, the atom packed by an independent nested loop; corpora ordinary, all-negative and a NaN scale reaching exactly one output row. Two mutants (swapped row factors, a column-major atom) fail by value. Not covered: tiling of several atoms, fp8/fp4 element types, the CUTLASS config templates (atom recalled from `blockscaled_layout.hpp`, UNVERIFIED against a checkout).

---

## `0.60.21` — docs: review records

Documentation only; no code change.

## `0.60.20` — feat: Layout by-mode coalesce, and the zipped/tiled/flat divide and blocked/raked/zipped/tiled/flat product variants (IR-union cute.md rows 7, 10, 11)

`unpopped-vocab`: `Layout::coalesce_profile`, `logical_divide_by_mode`, `zipped_divide`, `tiled_divide`, `flat_divide`, `blocked_product`, `raked_product`, `zipped_product`, `tiled_product` and `flat_product`. Each applies the existing single-mode `logical_divide` / `logical_product` to every top-level mode and regroups the pairs, so none can disagree with those on a mode; a mode that does not divide is declined (`NotDivisible`), never guessed. Additive; pure vocabulary. Pinned by `tests/layout_algebra_variants.rs` (hand-computed examples plus a brute-force reading of every coordinate, each checker run against a broken grouping). The groupings are UNVERIFIED against CUTLASS `cute/layout.hpp` (not re-read).

---

## `0.60.19` — Added: tools/gate.sh (full and fast local gate with the path rule), tools/gate-locked.sh (one gate at a time), tools/gate-daily.sh, tools/test-gate.sh, docs/gate.md

The local pre-PR gate is now in the repository: a fast gate (the cpu-c leg is a compile check plus a run of the cpu-c test files the diff touches) allowed only when the diff touches none of the listed paths, with the rule printed and enforced in the script (exit 3 on a forbidden path); a lock so two gates never run at once (stale after 3 h or a dead pid); a daily full gate on origin/main. Measured 43 minutes full, 34 of them the cpu-c runtime leg. The forge's required checks are unchanged. Tests include a mutant of the rule. Tools and docs only.

---

## `0.60.18` — Added: the K role set for contraction keys (KISS 0.24.0 6.6-0023a): `ContractionRoles::with_k_more_axes`, K class and divisibility from the product of every K extent (plan E4)

`unpopped_vocab::ContractionRoles` gains further K axes (`with_k_more_axes`, `k_more_axes`; the struct is `non_exhaustive` with private fields, so the change is additive). The key derivation takes the K size class and divisibility from the product of every declared K extent and declines `ContractionAxisInvalid` for a further K axis that repeats K, another further axis, M or N, or lies outside its operand. The four KISS 0.24.0 vectors that were the E1a `KNOWN_GAP` now pass and the gap list is empty. The op layer is unchanged and pinned: the plan gate still refuses two `ContractedK` axes by name (`RolesInvalid`, plan-layer multi-K is ROADMAP D2), so a two-K cell derives a key but does not plan. Plan: `docs/design-union-batch1-consumer.md` section 6.

---

## `0.60.17` — feat: lift_elementwise_multi, a multi-output and u8-output lift that reads the real Slang emitter spelling (ROADMAP U67)

`unpopped-convert`: `lift_elementwise_multi` lifts an elementwise kernel that stores several outputs (`output0`, `output1`, ..., one store each at one index) into a multi-output `OpDef`, with a per-output element type (`Some(U8)` for a mask beside a float value). A declared output with no store, a store to an undeclared output and stores at different indices are refused; `lift_elementwise` is unchanged. ROADMAP U67. Tested against the real spelling: the kernels fishstringer-slang-emit (origin/main `46988a72`, fishstringer#58) emits for `sum_and_product` and `dropout_like` are lifted and run on the oracle against Rust references. Reading them needed identity `(float)` casts (only to the compute type; any other cast is refused) and the `(uint8_t)` store-site cast and `(c ? 1.0 : 0.0)` predicate of a mask output, all inside `lift_elementwise_multi`; the single-output lifts are unchanged.

Adds docs/design-swizzled-allocation.md, written by unpopped-leaves at the primary lane's answer (option b): it states what the kernel.rs and kernel_check edit must do for a layout and a swizzle on an allocation. Docs only: no code, no version, no CHANGELOG edit. The edit itself is the primary lane's and rides T1 of docs/design-tile-and-schedule-plan.md.

---

## `0.60.16` — Added: gather/scatter GEMM conformance kernel (CUTLASS survey row 13)

`crates/unpopped/tests/kernel_gather_gemm.rs` and `tests/support/gather_gemm.rs`: `D[idx_d[m]][n] = sum_k A[idx_a[m]][k] B[k][n]` with `I32` index buffers read in the kernel, a repeated gather row, a negative (skipped) scatter index and rows of `D` no problem row reaches (poisoned, so a stray write shows). Checker-valid and run on the oracle against a host scatter reference over three corpora (ordinary, all-negative, a NaN in the doubly gathered row that must reach exactly the scattered D row). Mutants fail by value (mirrored scatter, scatter ignored, negative index clamped); applying the gather index to the scatter is recorded as an oracle `DataRace` trap, not a wrong number. Not covered: pointer-array batched GEMM (row 12), float atomics for colliding scatter indices, and the plan-level `Indexed` contraction.

`crates/unpopped/tests/kernel_mixed_input.rs` and `tests/support/mixed_input.rs`: integer weights (`I8`, packed `I4`) widened to `F32` and scaled per group (group 4) by `F16`, `Bf16` or `F32` scales, with and without a zero point, against `F16`, `Bf16` or `F32` activations, `F32` accumulation. Five weight/scale/activation combinations in both modes are checker-valid and run on the oracle against a dequantize-the-whole-matrix-first reference using the `half` crate; corpora include the `I8` extremes, a NaN activation (reaching exactly one output column) and an all-negative weight block. Mutants (scale per row, zero after the scale, zero sign) fail by value. Not covered: `I2`, fp8 activations, the LUT int4-to-fp8 re-encoding (row 18), register-shuffle layouts (row 19), group sizes other than 4, and the CUTLASS collective itself (UNVERIFIED against a checkout).

---

## `0.60.15` — docs: review records

Documentation only; no code change.

## `0.60.14` — Added: `ExecId::{ClusterCtaId, ClusterDim, WarpgroupId}`

Three new variants of the `non_exhaustive` `ExecId` (ROADMAP IR-union `cute.md` row 28): `ClusterCtaId(axis)` and `ClusterDim(axis)` are PTX `%cluster_ctaid` and `%cluster_nctaid` (`0` and `1` in a launch without clusters), and `WarpgroupId` is the thread's subgroup index divided by four (a warpgroup is four consecutive subgroups, `Scope::Warpgroup`), so it needs a launch that names a subgroup size like the other subgroup ids. The oracle reads them from the launch and the thread's position; the checker already guards the axis (`0..=2`) and the subgroup size. `unpopped-cpu-c` declines them by name through its existing `other => refuse(..)` arm (not pinned by a test here). The uniformity analysis treats them as divergent, the conservative answer; `unpopped` is making the cluster ids precise in `kernel_uniform.rs`. `smid` and `clock` are not added: their value is a property of the hardware run, with no meaning the oracle could state. Verified by `tests/kernel_cluster_ids.rs`.

---

## `0.60.13` — Fixed: ExecId::ClusterCtaRank is block-uniform in the barrier-uniformity rule (divergent only with a Cluster or Device barrier in the kernel)

The block's index in its cluster is the same for every thread of a block, like `BlockIdx`, so a `Block` or `Subgroup` rendezvous under `if (cluster_ctarank == 0)` is no longer refused as divergent; a kernel that also holds a `Cluster` or `Device` barrier still treats it as divergent (its threads span the cluster's blocks). More permissive than 0.60.9, which read the leaf as divergent (the conservative reading the leaves lane noted on #428). Not breaking: it admits kernels that were refused.

---

## `0.60.12` — Added: grouped, depthwise and transposed convolution conformance kernels (CUTLASS survey rows 46 and 48)

`crates/unpopped/tests/kernel_conv_grouped.rs` and `tests/support/conv_grouped.rs`: a grouped forward convolution (G = 2, filter `[K, R, S, C/G]`), a depthwise one (G = C = K), both with stride (2, 1), dilation (1, 2) and asymmetric padding (top 1, bottom 0, left 2, right 1), and a transposed convolution (gather form) whose output padding enlarges the output. Each is checker-valid and runs on the oracle against a host scatter reference over integer data. Mutants (interleaved groups, first group only, a wrong padding sign) fail by value. Recorded: the interleaved-groups mutant is equivalent at G = K (depthwise), so it is asserted on the grouped geometry only. Not covered: 1D and 3D, split-K convolution, `NHWC` plan-layer Im2Col, and the data and filter gradients of the grouped case.

`crates/unpopped/tests/kernel_attention_gqa_mla.rs` and `tests/support/attention_gqa_mla.rs`: a grouped-query decode kernel (4 query heads over 2 KV heads, query head `h` reads KV head `h / 2`) and a multi-head latent attention decode kernel in the absorbed form (latent cache plus a shared rope key, up-projection in the kernel). Both are checker-valid and run on the oracle. GQA is compared with a two-pass reference over three corpora (ordinary, all scores negative, a NaN confined to one KV head, which must reach exactly the two query heads that read it). MLA is compared with the expanded reference (`k = W_UK c`, `v = W_UV c`, plain softmax), so the absorption identity is also checked. Four mutants (interleaved KV head, single KV head, dropped rope term, transposed up-projection) fail. Not covered: prefill, paged or causal GQA/MLA, FlashMLA's split-KV, and real DeepSeek weights (UNVERIFIED against their kernels).

`crates/unpopped/tests/kernel_interleaved.rs` and `tests/support/interleaved.rs`: a GEMM with `A` in `ColumnMajorInterleaved<4>` and `B` in `RowMajorInterleaved<4>` (read as extra coordinates of a rank-3 logical buffer) and a 1x1 convolution over an `NC4HW4` input (rank 5). Both are checker-valid and run on the oracle against references computed from the logical matrices, with operands packed by independent flat-offset formulas, over an ordinary, a NaN and an all-negative corpus. Two in-range mutants fail by value (`A` read with major and minor swapped; a wrong conv minor coordinate). Recorded: the same swap on both GEMM operands is a permutation of `k` and an equivalent mutant, so it is not used. Not covered: the plan-layer `View::Layout` path, int8 element types, and other interleave widths (CUTLASS layout formulas recalled, UNVERIFIED against a checkout).

---

## `0.60.11` — Added: `Swizzle::in_elements`, a byte-address swizzle read over elements

`Swizzle::in_elements(width_bytes)` in `unpopped-vocab::layout_algebra` (`docs/design-swizzled-allocation.md` section 2): for a power-of-two element width `w = 2^k` with `k <= base`, the swizzle with `base - k` that satisfies `byte.apply(i*w) == w * elems.apply(i)`. Declines a non-power-of-two width (`NotDivisible`) and a width wider than `2^base` (`BadSwizzle`). CuTe's upcast of a layout atom was not read (**UNVERIFIED** against `cute/layout.hpp`, `cute/swizzle.hpp`; no local facts directory); pinned by the identity, checked over a grid of swizzles and every offset below 4096, with a broken derivation that must fail. Additive; no kernel or IR change.

---

## `0.60.10` — docs: review records

Documentation only; no code change.

## `0.60.9` — Added: `ExecId::ClusterCtaRank`, the block's index in its cluster

A new variant of the `non_exhaustive` `ExecId` (ROADMAP IR-union `cute.md` row 28, "cluster rank"; PTX `%cluster_ctarank`, x fastest). The oracle reads it from the launch's cluster dimensions and the block index, `0` in a launch without clusters (every block is a cluster of one). No checker change: the leaf needs a launch like every id. `unpopped-cpu-c` declines it by name through its existing `other => refuse(..)` arm (not pinned by a test here). The uniformity analysis treats it as divergent, the conservative answer; a precise rule (uniform within a block) is a `kernel_uniform.rs` change left to the primary. Verified by `tests/kernel_cluster_rank.rs` (1D and 2D clusters worked by hand, the no-cluster control).

---

## `0.60.8` — Added: `Cast` between `F32` (and the integers) and `F8E3M4` / `F8UE4M3` on the oracle (KISS 0.24.0 union batch 1, plan E1b)

`Cast(Cast(x, f8e3m4), f32)` and the same through `f8ue4m3` run on the oracle as intermediate values. `F8E3M4` (IEEE-style, bias 3) rounds to nearest even and overflows like IEEE (infinity under `Wrap`, the largest finite value 15.5 under `ClampFinite`); `F8UE4M3` (the unsigned NVFP4 scale) takes only `Saturation::ClampFinite`, saturates at 448, sends NaN to its one NaN code `0x7F` and a value at or below zero to 0 (the IR's rule, UNVERIFIED against a vendor conversion). Checked against KISS's decode vectors for both formats and an exhaustive round trip of every `F8E3M4` code and every finite `F8UE4M3` code. A kernel still cannot declare a local, parameter or allocation of either dtype (`KernelError::DtypeNotComputed`): load, store and arithmetic wait. `unpopped-cpu-c` declines the casts by name. Additive: no enum variant added. Plan: `docs/design-union-batch1-consumer.md`.

---

## `0.60.7` — Added: `Layout::{make_ordered_layout, recast_layout, max_common_vector, max_common_layout}`

Pure vocabulary in `unpopped-vocab::layout_algebra` (`ordered.rs`; ROADMAP IR-union rows 12 and 13, `cute.md`). `make_ordered_layout` builds the compact layout whose strides follow an order; `recast_layout` re-reads a stride-1 layout at another element width (restricted form: declines by name what CuTe's general rule might accept, and a widening that leaves the stride-1 extent at 1 cannot be narrowed back); `max_common_vector`/`max_common_layout` are the contiguous run two layouts agree on, through `right_inverse` and `composition`. **All four are UNVERIFIED against `cute/layout.hpp`** (names and intent only). `make_identity_layout` is not added: CuTe's takes basis strides, which integer strides cannot hold (the TMA basis-stride gap). Verified by `tests/layout_algebra_ordered.rs`: hand examples with refusal controls, a brute-force reading of the common vector and layout over 11 pairs, a round trip, and a broken variant per checker. Additive; no kernel or IR change.

---

## `0.60.6` — docs: review records

Documentation only; no code change.

## `0.60.5` — Added: a matrix-state scan conformance kernel (CUTLASS survey row 93)

`crates/unpopped/tests/kernel_ssd_scan.rs` and `tests/support/ssd_scan.rs`: the scan inside a Mamba2 SSD block (a 2 x 2 state, `H_t = a_t H_{t-1} + B_t (outer) x_t`, readout `y_t = C_t^T H_t`) as one `Stmt::CollectiveTuple { ScanWith }` over a five-component state with a module combine. Asserted: `check_module` is `Ok` at block and subgroup scope; the oracle run equals an independently written sequential recurrence bit for bit over three corpora (a negative decay, a zero decay, an all-negative last row, a NaN input); three mutants (wrong decay scale, dropped decay product, reduce for scan) fail the comparison. Not covered: scopes above subgroup and block, a chunked multi-block SSD, and the real Mamba2 kernels (UNVERIFIED against them).

---

## `0.60.4` — Added: `Layout::{group, append, prepend, replace, dice, filter_zeros, filter}`, the structural layout operations

Pure vocabulary in `unpopped-vocab::layout_algebra` (CuTe `01_layout.md` names and meaning; ROADMAP IR-union row 6, `cute.md`). `group` nests a range of top-level modes without changing the index-to-offset map; `append`/`prepend` add a mode at either end; `replace` swaps one; `dice` is the complement of `slice`; `filter_zeros` sets stride-0 extents to 1 and `filter` also coalesces. `filter_zeros`/`filter` semantics are UNVERIFIED against `cute/layout.hpp` (taken from the documentation's description). Verified by `tests/layout_algebra_structural.rs`: hand examples, brute-force properties over eight layouts, and a broken variant per checker that must fail. Additive; no kernel or IR change.

---

## `0.60.3` — docs: review records

Documentation only; no code change.

## `0.60.2` — docs: review records

Documentation only; no code change.

## `0.60.1` — Docs: the oracle edge rules of subgroup collectives are stated and pinned (shuffle up/down/xor, idx, ballot)

`CollectiveKind::Shuffle` and `Vote` now state the edge rules the oracle always applied: `Idx` reads lane `operand mod n` (Euclidean; design), `Up`/`Down`/`Xor` give a lane with no source its own value (inherited from PTX ISA 9.5 section 9.7.10.6 `shfl.sync`, cited), a ballot is defined for 32 lanes and a typed trap beyond (design). `docs/design-kernel-collectives-edges.md` says the IR defines the edge and an emitter must spell it or decline by name; `tests/kernel_collective_edges.rs` pins delta and mask 0, 1, n - 1, n, n + 1, `Idx` operands n, n + 1 and -1, and a ballot at 32 and 33 lanes. No behaviour change.

---

## `0.60.0` — **BREAKING**: seven new `ElementKind` rows from KISS 0.24.0 union batch 1 (`F128` `I128` `U128` `I256` `U256` `F8E3M4` `F8UE4M3`)

`ElementKind` is not `non_exhaustive`, so every external exhaustive match breaks (baracuda emit and parse, vulkane, bonefish, fishstringer, rockfish, fuel `element_kind_to_dtype`); each must decline the seven by name until it lowers them. The rows are storage and key identity only (KISS 6.1-0017 to -0020: `f128`, `i128`, `u128`, `i256`, `u256`, `f8e3m4`, `f8ue4m3`, appended after `f6e3m2`; `ElementKind::ALL` is 35 for 34 tokens): the key codec, `dtype_storage_bits` and `dtype_numeric_kind` carry them; `F8UE4M3` is a scale type that declines at operand 0; `check_kernel` refuses a kernel that declares one with the new `KernelError::DtypeNotComputed` (a `non_exhaustive` enum: no compile break) and a `Cast` into one stays `IllegalCast`; `unpopped-cpu-c` declines them. The KISS corpus is re-vendored at `a9ad8cf` (0.24.0); four K-role-set derivation vectors (6.6-0023a) are the named gap for a later phase. Plan: `docs/design-union-batch1-consumer.md`. Verified: the manifest, derivation (88 vectors) and byte-match tests pass; a mutant with the declaration guard off fails the refusal test.

---

## `0.59.3` — Docs: one batch of design notes and patent-hold rewrites (board 500 plan, 502 holds, Q1 table, tcgen05.cp note, Slang by-design rows)

Six docs branches in one: (1) the combined board-500 plan `docs/design-tile-and-schedule-plan.md` (Q1 A tile value, Q2 A Schedule vocabulary; phases, one breaking release B1, migration sheet, patent gates, the cluster ruling that Stmt, MemorySpace and ElementKind stay exhaustive) with dated SUPERSEDED notes at ROADMAP P9 and U8, `options-u8-copy-atoms.md`, `ir-union-rulings.md` and `design-opaque-tile-mma.md`; (2) the cluster-flag patent hold replaced by the narrow no-fusing hold and (3) the warp-role hold narrowed, each with its date, basis and conditions; (4) section 7 of `ir-union-rulings.md`, the Q1 table of multi-result tile ops from the union rows; (5) note 5l of `design-wgmma-descriptors.md` on `tcgen05.cp` placement (two sources; multicast UNSPECIFIED-pending) and ROADMAP rows U61 (Tcgen05Cp), U62 (a simplest-launch second fixture form, with the answers so far) and U64 (wide integers); (6) Slang union rows 50 and 52 scored Partial / No by design (KISS#849). Docs only, no gate.

---

## `0.59.2` — Added: `unpopped::schedule`, a `ScheduleSpec` vocabulary and `check_schedule` (board 500 Q2, plan phase S1)

A schedule states how a kernel is run, never what it computes: the tile shape hierarchy (block, warp, instruction), the stage count, the work division (data-parallel, persistent, stream-K, split-K), the shared-memory carveout, the epilogue tile and the cluster shape. `check_schedule` refuses a spec that is not self-consistent (zero extents, tile levels that do not nest, a zero stage count, split-K of fewer than two slices, an epilogue sub-tile that does not divide its tile); `ScheduleSpec::set_fields` lists what a spec sets so an emitter honours each field or declines it by name. Additive: no field of `KernelFn` carries a spec yet (the carrier rides the plan breaking release B1) and the oracle ignores a schedule. `schedule_fixtures()` gives specs for a decline test. Plan: `docs/design-tile-and-schedule-plan.md`.

---

## `0.59.1` — docs: review records

Documentation only; no code change.

## `0.59.0` — **BREAKING**: `check_kernel` refuses a `Subgroup` collective after a lane-divergent `Return` (`KernelError::CollectiveAfterReturn`)

A `Return` under control that may differ between the lanes of one subgroup takes some lanes out; a `Subgroup`-scope `Collective` or `CollectiveTuple` after it ran over every lane in the oracle and over the lanes still active on a device, so it had no single meaning. `check_kernel` and `check_module` now refuse such a kernel with the new `KernelError::CollectiveAfterReturn` (the enum is `non_exhaustive`). **Behaviour change (the shape now refused):** `if (<lane-dependent condition>) return;` followed, anywhere later in the kernel body, by a `Subgroup` `Collective` or `CollectiveTuple`, with a lane-dependent condition being one that may differ between the lanes of a subgroup (an expression of `threadIdx.x`, the lane id, or a local derived from a load or a lane-dependent value). It was admitted before. **The shapes that stay admitted:** a `Return` whose condition is uniform across each subgroup (built only from `blockIdx`, `blockDim`, scalar parameters, constants, `tid >> log2(N)` or `tid / N` with `N` the one subgroup size the launch states, and `threadIdx.y`/`.z` only when the launch states one subgroup size that divides the block x extent), which is the `if (row >= nrows) return;` guard of the gguf mmvq kernels; a `Return` after the collective; a `Return` before a `Barrier` (unchanged); and a `Block`-scope collective (unchanged). Also, `threadIdx.y` and `.z` are now lane-uniform when the launch states one subgroup size that divides the block x extent, so `if (row >= nrows) return;` with `row` built from `threadIdx.y` is not refused, and a subgroup collective under `if (threadIdx.y == 0)` is admitted. **U63 moves in both directions.** It refuses the subset-`Return` shape above, and it ADMITS what the old conservative rule refused: a subgroup collective in control built from `threadIdx.y`/`.z` (or a `Return` on it) when the launch states one subgroup size dividing the block x extent. The visible case is the lifter's mmvq-shaped call that is not the kernel's last statement: `unpopped-convert/tests/kernel_body_early_exit_callee.rs::a_call_that_is_not_last_does_not_end_the_kernel_with_its_return` asserted `lift(..).is_err()` (the callee's `if (row >= nrows) return;` becomes `if (row >= nrows) {} else { .. shuffle .. }` and `row` came from `threadIdx.y`, which the old rule read as lane-divergent); that assertion flipped on purpose, and the test now lifts the kernel, runs it on the oracle (`[528, 5]` and `[0, 5]`) and fails with the y/z rule switched off (`BarrierDivergent`). The older-line case `a_guard_return_before_a_warp_shuffle_in_the_last_called_function_lifts_and_runs` also depends on the rule. `unpopped::fixtures::divergent_fixtures()` (feature `fixtures`) gives two kernels the checker refuses, each with its error. Board 506 (ROADMAP U63). Verified red first: the divergent kernels were admitted before the change; each refusal has its uniform control beside it.

---

## `0.58.9` — docs: review records

Documentation only; no code change.

## `0.58.8` — docs: review records

Documentation only; no code change.

## `0.58.7` — Added: the measured-exactness ledger answers for kernel-layer kernels (`kernel_key`, `ExactnessRecord::for_kernel`, `ExactnessLedger::{find,lookup,admit}_kernel`) (U59 slice 1)

Non-breaking and additive. `unpopped::exactness` recorded measurements (device stamp, kernel hash, `Exact`/`Flushes`, coverage) only for a plan-layer op body (`body_key` over a `ScalarExpr`), so a kernel from `Backend::lower_kernel` could not be recorded or asked. `kernel_key(&KernelFn, dtype)` (`"kernel:{dtype}:{serde-JSON of the KernelFn}"`, prefix pinned, apart from every `body_key`) keys it, and the new entry points run the **same** `find` / `lookup` / `admit` logic over it (the op-layer methods are now thin wrappers over one key-string implementation; their behaviour and tests are unchanged): a `Flushes` dominates, only an exhaustive `Exact` admits, a record for another stamp, hash, kernel, dtype or an op body is not consulted, the same-device `UseArgs` offer works. A kernel-layer `Exact` is usually a sampled run and admits nothing; the verdict that matters is a measured `Flushes`, which declines `Exact` on one mismatch (vulkane's Metal finding: f32 and bf16 flush subnormals, f16 preserves). Unpopped still never probes a device: the emitter lane's harness runs the kernel and hands the record in. No field on `GeneratedKernel` and no new type (design `docs/design-kernel-fidelity.md`; PM ruling A, 2026-11-26: a local extension, no KISS value, which has none admitting flush, 6.17-0002). Tests: `tests/exactness_kernel_layer.rs` (each assertion beside its control, JSONL round trip, the key pin); a seeded mutant of the key's dtype and one of `Flushes` dominance each turn it red. Not here: the shared probe recipes, and the MSL records (vulkane's harness output).

---

## `0.58.6` — Added: the `m16n8k8` tf32 MMA atom (`MmaAtom::nvidia_m16n8k8_tf32_f32`) and the `MmaAtom::with_tf32_inputs` rounding flag (U57)

Not breaking (a new constructor and a `#[serde(default)]` flag; no variant or public struct literal changes). PM ruling Q5 (B): no tf32 `ElementKind`; the operands are `F32` fragments and the **compute rule** rounds `A` and `B` to tf32 (10 explicit mantissa bits, ties away from zero, `cvt.rna.tf32.f32`) before the products, which stay exact in `f64` and sum in ascending `k` from `C`, rounded once to `F32`. Fragment layouts (PTX ISA 9.5 9.7.16.5.7, Figures 75, 78, 80, read as text; `gid = lane / 4`, `tig = lane % 4`): `A` value `i` is row `gid + 8 * (i % 2)`, column `tig + 4 * (i / 2)`; `B` value `i` is row `tig + 4 * i`, column `gid`; `C`/`D` as every `m16n8` atom. CUTLASS `SM80_16x8x8_F32TF32TF32F32_TN` (`mma_traits_sm80.hpp`, BSD-3, facts only) gives the same maps (different source and method). `unpopped-cpu-c` spells the rounding in C. Tests: `tests/kernel_mma.rs` (fragments placed by the PTX formulas, an independent exact-scaling tf32 reference, and a control that the unrounded result differs), `unpopped-cpu-c/tests/kernel_mma_emit_agrees.rs` (oracle and C agree on operands whose dropped mantissa bits matter). Closes the CUTLASS union row 76 (tf32 as an MMA operand) as ruled.

---

## `0.58.5` — Added: `unpopped::fixtures` (feature `fixtures`): one checker-valid kernel or module per `Stmt` variant, for emitter decline tests (U60)

Non-breaking, additive, behind the `fixtures` cargo feature (normal builds do not carry it). `unpopped::fixtures::fixtures()` returns one small kernel, or one module with its entry index, for each of the 46 `Stmt` variants, so an emitter's decline test can assert the emitter's own refusal text while the checker passes; `fixture(name)` looks one up and `needs(name)` says what it needs. `variant_name` is an exhaustive `match` with no wildcard arm and `ALL` is generated from the same list, so a new `Stmt` variant fails the build under the feature until it has a fixture. Unit tests assert that every variant has exactly one fixture, that every fixture passes `check_kernel` or `check_module`, and that each fixture really contains a statement of its own variant. `CollectiveTuple`, `Call`, `CallTuple` and `ExternCall` are modules; `MulticastLoadReduce` needs a two-device launch; `Tcgen05Mma`, `Tcgen05Ld`, `Tcgen05Alloc` and `Tcgen05Dealloc` use tensor memory; `Wgmma` and `Tcgen05Mma` use the oracle-only row-major operand layouts.

---

## `0.58.4` — Added: exclusive `Max`/`Min`/`Prod` collective scans and a `Prod` fold, for the kernel-layer `Stmt::Collective` (U53, Slang `WavePrefixMin/Max/Product`)

Non-breaking (no new variant or field: `ReduceOp::Prod` already existed). `check_kernel` now admits `ReduceOp::Prod` for a collective `Reduce` or `Scan` (any integer, `F32`, `F64`), and an **exclusive** `Max`/`Min`/`Prod` scan, which it refused before. Lane 0 of an exclusive scan is **the identity of the fold**: `-inf` for `Max`, `+inf` for `Min` and 1.0 for `Prod` on a float; the type's least value, greatest value and 1 on an integer. PM ruling Q12 says "follow the exclusive `Mean` precedent"; the reading (PM, 2026-11-26) is its *shape*, not its NaN, which is `Mean`'s `0 / 0` and has no counterpart for these monoids. The earlier text of the ruling ("float lane 0 is NaN", `docs/ir-union-rulings.md` line 22, ROADMAP U53) was the lane's recommendation and is corrected. `Prod` on integers wraps; on floats it rounds once to the type. `unpopped-cpu-c` lowers all of it (`INFINITY` for the float identities), and its differential against the oracle covers the new folds at `I32` and `F32`, block and subgroup scope. Tests: `tests/kernel_collective.rs` (hand-written expected arrays), `unpopped-cpu-c/tests/kernel_collective_emit_agrees.rs`; a seeded mutant of the integer `Max` identity turns the oracle test red. Not here: `And`/`Or`/`Xor` on floats, tuple collectives.

---

## `0.58.3` — Added: `AccumSpec::Fp8FastAccum { k_step, promote_every, mantissa_bits }` (U56, union row CUTLASS 72)

A fast-accumulate FP8 contraction policy, stated by the software-documented parameters of such kernels (CUTLASS's promotion interval, Triton's imprecise-accumulation count) and not as a claim about a chip. `Fp8E4M3FN` or `Fp8E5M2` operands, exact products, an imprecise accumulator of `mantissa_bits` mantissa bits rounded every `k_step` elements and promoted into an `f32` accumulator every `promote_every` steps. The oracle models it (`oracle/accum_policy.rs`); the plan gate declines a zero parameter, a mantissa width outside 1..=23 or a non-FP8 operand (`AccumPolicyMismatch`); the declared bound is in `docs/accum-policies.md`. Verified by unit tests against an integer reference over a corpus that separates every parameter from an exact sum, and by `tests/contraction_fp8_fast_accum.rs`. The kernel lift still declines every policy but `WideFloat`, so `unpopped-cpu-c` has no reference yet (as for the other policies). `AccumSpec` is `#[non_exhaustive]`: not breaking.

---

## `0.58.2` — Docs: measured exactness for kernel-layer kernels (design) and ROADMAP rows U59, U60

`docs/design-kernel-fidelity.md`: the measured-exactness ledger (`unpopped::exactness`) already exists and is keyed only by a plan-layer body, so a kernel-layer kernel's measurement (for example a device that flushes subnormals) has nowhere to be recorded. The note proposes an additive kernel key and entry points over the same ledger, plus shared probe recipes, and withdraws the first draft's new `KernelFidelity` type. ROADMAP gains rows U59 (kernel-layer exactness) and U60 (a fixtures module, one valid kernel per `Stmt` variant). Design only, nothing built; docs-only, no gate.

---

## `0.58.1` — Docs: the descriptor design note and the U8c emitter migration note

Docs only (`docs/design-wgmma-descriptors.md`, `docs/emitter-migration-u8c.md`): the WGMMA descriptor design and the migration note for emitters, which now names 0.58.0 for the U8c batch. No code change; not breaking. Fragment added by pm-assist so the docs-only PR carries a patch version.

---

## `0.58.0` — **BREAKING**: `Stmt::Tcgen05Alloc`, `Tcgen05Dealloc`, `Tcgen05RelinquishPermit` and the trap `KernelTrap::TmemMisuse` (U8c slice 4)

Tensor memory is now allocated and released by statements, as PTX has it, and the oracle enforces the contract. New `Stmt` variants `Tcgen05Alloc { d, ncols }`, `Tcgen05Dealloc { d, ncols }` and `Tcgen05RelinquishPermit` (`.cta_group::1`), and a new `KernelTrap::TmemMisuse { what }`. **Breaking** for every exhaustive `match` over `Stmt` or `KernelTrap` (`unpopped-convert`, `unpopped-cpu-c`, the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild) and **behaviour-breaking** for a `Tcgen05Mma`/`Tcgen05Ld` kernel: its `Tensor` allocation must now be allocated first and deallocated before the block ends, with a declared column count that is a power of two from 32 to 512 (a kernel that used the old static tensor memory traps `TmemMisuse`). Rules, from the PTX ISA 9.5 text read for this change (9.7.18.1.2 "The unit of allocation is 32 columns and the number of columns being allocated must be a power of 2" and "All of the Tensor Memory that was allocated in a kernel, must be explicitly deallocated before the kernel exits"; 9.7.18.7.1 `nCols` "in the range [32, 512]", "it is illegal for a CTA to perform tcgen05.alloc after any of its constituent threads execute tcgen05.relinquish_alloc_permit", "The number of columns allocated must not increase between any two allocations in the execution order within the CTA"): the checker admits an `nCols` that is a power of two from 32 to 512 and equals the allocation's declared columns; the oracle traps a `tcgen05` statement on tensor memory that is not allocated, an allocation twice, an allocation after `relinquish_alloc_permit`, a column count that grows between two allocations, a deallocation that does not match, and an allocation still live when the block ends. The instruction is `.sync.aligned`, issued by a whole warp: the oracle acts on the warp's first lane. Not modelled: the address `tcgen05.alloc` writes to `[dst]` (the allocation is named by index and addressed by column), `.exclusive`, `cta_group::2`. The serial C refuses them like the other `tcgen05` statements. Tests (`tests/kernel_tcgen05.rs`): every earlier `tcgen05` test now allocates and deallocates; missing allocation, missing deallocation, double allocation, allocation after relinquish (with the ordinary relinquish-after-alloc control), use after deallocation, a growing column count (with the shrinking control), and the checker refusals.

Not breaking on its own (a new statement and a wider accepted set; every exhaustive match inside this workspace is updated), but it rides the stacked U8c series. `CopyUnpack { dst, src, groups, bar }` copies `groups * 16` `F4E2M1` elements from a packed global buffer (two per byte, low nibble = even index, the KISS packing) into a `U8` `Shared` allocation as 16-byte slots (8 data bytes then 8 zero pad bytes; PTX ISA 9.5 Figure 207) and completes `groups * 16` bytes on an `mbarrier`, like `CopyBulk`; it moves whole bytes, so U9b (sub-byte buffers are read-only in kernels) is unchanged. A `Tcgen05Mma` whose `ab` or `b_ty` is `F4E2M1` reads that tile from such bytes (row-major, 32 elements = two slots per row; the other operand may be an 8-bit float; `acc` F32 or F16; negate flags work). `types::elem_bits(F4E2M1)` is now 4 (it panicked before), so a kernel can name an `F4E2M1` buffer. **Tags:** the slot padding is PTX's for `.kind::mxf8f6f4`; for the unscaled `.kind::f8f6f4` it is inferred (CUTLASS-shared type tags, PTX silent; PM ruling 2026-11-26), and the nibble order inside a slot is assumed to carry over from the buffer packing. Not built: FP6 (no KISS buffer packing pin), canonical layouts for 4-bit tiles, the scale kinds. `unpopped-cpu-c` refuses the statement.

Not breaking on its own (`b_ty` defaults to `None`, meaning B has A's type), but it rides the stacked U8c series. `Tcgen05Mma.ab` may now be `Fp8E4M3FN` or `Fp8E5M2` and `b_ty` the other; with 8-bit inputs `K` is 32 per instruction (PTX ISA 9.5 Table 50), `RowMajor` and (slice 2, below) `Canonical` tiles are admitted, and the accumulator stays `F32`. The type codes were read from PTX Table 53 and agree with CUTLASS `mma_sm100_desc.hpp`. Not built: FP6/FP4 (no `ElementKind`; U47), block-scaled `mxf8f6f4` (board 501), sparse, `F16` accumulate. A row-major tile's row is now `k` elements long in the oracle (16 for the 16-bit kinds, unchanged for them).

Slice 2: an 8-bit `Tcgen05Mma` tile may use a `Canonical` layout (no swizzle, or 32/64/128-byte swizzle, K- or MN-major): the core-matrix row is 16 bytes, so `T = 16` elements and K = 32. `OperandLayout::element_offset_sized` takes the element size; `element_offset` is the 16-bit case.

New fields `m: u32` (128 by default) and `d_lane: u32` (0 by default) on `Stmt::Tcgen05Mma` (`#[serde(default)]`, so stored kernel text still parses; a struct-literal `Stmt::Tcgen05Mma { .. }` outside the crate no longer compiles: **breaking** for `unpopped-convert`, `unpopped-cpu-c` and the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild). `m = 64` is `tcgen05.mma.cta_group::1` with `M = 64`, non-`.ws`: **Layout F** of PTX ISA 9.5 9.7.18.10.5.6, read as page images (Figures 221 and 222): "4x1 (1/2 datapath utilized)", lane alignment "Layout 0 or 16"; rows 0-15 live in warp 0's quadrant, 16-31 in warp 1's, 32-47 in warp 2's, 48-63 in warp 3's, at the `tcgen05.ld`/`st` addresses `0x0000|0x0010`, `0x0020|0x0030`, `0x0040|0x0050`, `0x0060|0x0070` (the lane field is the high half-word). So with `m = 64` row `r` of `D` is tensor-memory lane `32 * (r / 16) + d_lane + r % 16`, the 16 rows filling the lower (`d_lane` 0) or upper (`d_lane` 16) half of each 32-lane quadrant; with `m = 128` row `r` is lane `r`, as before. **Second method:** CUTLASS `include/cute/atom/mma_traits_sm100_frag.hpp` (commit 5c179edeb3e2, BSD-3-Clause, facts only), `tmem_frg` for `N_SM == 1`, `M_MMA == 64`: the "Half subpartitions layout atom" `Layout<Shape<Shape<_16,_4>,Int<N_MMA>>, Stride<Stride<_1,_32>,_128>>`, i.e. lane `m0 + 32 m1` with `m0 = r % 16`, `m1 = r / 16`: the same mapping for alignment 0; its `tile_stride` (2 for `NonInterleaved`, 1 for `Interleaved`) is the second tile placed in the other half, consistent with the PTX alignment 16 but not decoded to the lane number here. The oracle writes `D` at that lane; a `Tcgen05Ld` of a lane no row was written to still traps. The checker admits `(m, d_lane)` = `(128, 0)`, `(64, 0)`, `(64, 16)`. Not here: `M = 32` (Layout G), `.ws` (Layout E), `cta_group::2` (Layouts A to C), `A` from tensor memory. Tests (`tests/kernel_tcgen05.rs`): the reference product at `m = 64` for both alignments at n = 8, 16, 64 with the expected row of each lane written from the figure; the unwritten half traps; the checker rules.

A new field `a_regs: Option<u32>` on `Stmt::Wgmma` (`#[serde(default)]` = `None`, so stored kernel text still parses; a struct-literal `Stmt::Wgmma { .. }` outside the crate no longer compiles: **breaking** for `unpopped-convert`, `unpopped-cpu-c` and the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild). `Some(f)` reads `A` from each thread's `Private` fragment `f` of 8 input elements instead of a shared-memory tile: `wgmma.mma_async` with `A` in registers (PTX ISA 9.5 9.7.17.5.1.2: "A vector expression containing four .f16x2 registers", elements `a0 .. a7`). The layout is **Figure 151 of the ISA, read as a page image** (the figure carries no text): warp `w` holds rows `16 w ..`; lane `l` holds `a0 a1` at row `l / 4`, columns `2 (l % 4)` and `+ 1`; `a2 a3` the same columns at row `l / 4 + 8`; `a4 a5` and `a6 a7` the same two rows 8 columns on. The oracle gathers the 128 threads' fragments into the 64 x 16 `A` at issue. The checker requires a `Private` fragment of exactly 8 elements of the input type and refuses a layout on a register operand (there is no transposed register-`A` form: the ISA syntax has only `imm-trans-b`). `wgmma.fence` before it is the emitter's, as for the accumulator. Tests (`tests/kernel_wgmma.rs`): the reference product with `A` in registers at n = 8, 16, 64; `A` in registers equals `A` in shared memory (two different mechanisms); a fragment filled in the wrong order gives another product; the checker rules.

---

## `0.57.0` — **BREAKING**: `OperandLayout` fields `a_layout`/`b_layout` on `Stmt::Wgmma`, the no-swizzle PTX canonical layouts, K- and MN-major (U8c slice 1)

New fields `a_layout` and `b_layout` (`OperandLayout`, `#[serde(default)]` = `RowMajor`, the meaning before) on `Stmt::Wgmma`, so a struct-literal `Stmt::Wgmma { .. }` outside the crate no longer compiles (**breaking** for `unpopped-convert`, `unpopped-cpu-c` and the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild; stored kernel text without the fields still parses). `OperandLayout::Canonical { major: K | MN, swizzle, lbo, sbo }` is the PTX canonical shared-memory layout (PTX ISA 9.5 9.7.17.5.1.2.1.3: K-major `((8,m),(T,2)):((1T,SBO),(1,LBO))`, MN-major `((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))`, `T` = 8 for a 16-bit element, offsets in bytes as the descriptor carries them). The oracle reads each tile through the layout (`OperandLayout::element_offset`); `RowMajor` stays oracle-only and an emitter for hardware refuses it (a plain row-major tile is not a layout the descriptor reads). `check_kernel` admits `Canonical` with no swizzle only (`Swizzle::{B32,B64,B128}` exist but are refused until the XOR is confirmed against the ISA figures), requires a leading offset, offsets that are nonzero multiples of 16 within the 14-bit descriptor field, a constant 16-byte-aligned tile start (so the descriptor base offset is 0, Baracuda's answer to Q1) and an injective in-allocation layout. Tests (`tests/kernel_wgmma.rs`): the reference product is byte-identical under five canonical layout pairs at n = 8, 16, 64 (the stores use formulas written independently in the test); a statement told a different layout than the one stored gives another product; the checker refusals; the text round trip and the default. Not here: swizzles, `Tcgen05Mma` layouts, `A` from registers.

A new `Stmt` variant, `ProxyFence { space }` (`fence.proxy.async.shared::cta`; only `Shared` is admitted), and a new `KernelTrap` variant, `MissingProxyFence { alloc }`. **Breaking** for every exhaustive `match` over `Stmt` or `KernelTrap` (`unpopped-convert`, `unpopped-cpu-c` and the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild against it) and **behaviour-breaking** for a kernel that stores to `Shared` and then runs a `Wgmma` or `Tcgen05Mma` over it without a fence: the oracle now traps it (a conforming kernel fences, as CUTLASS's `fence_view_async_shared()` does; the fence goes before the barrier that publishes the tile). Source: the PTX ISA 9.5 memory-model text read for this change (PM ruling Q11): 9.7.17.4 and 9.7.10.28.2 ("Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used"), 9.7.17.7.1 ("An async proxy fence must be used to establish an ordering between prior writes to shared memory matrices and subsequent reads of the same matrices in a wgmma.mma_async instruction"), 9.7.18.6.5 (the same for `tcgen05.mma`), and the `fence.proxy` description (bi-directional proxy fences "take effect within a single thread"; "The completion of a cp{.reduce}.async.bulk operation is followed by an implicit generic-async proxy fence"). Model: per `Shared` element the oracle remembers a generic-proxy writer whose own `ProxyFence` has not followed; a `Wgmma`/`Tcgen05Mma` tile read of such an element traps; a `CopyBulk` write is exempt. `wgmma.fence` is not a statement (it orders register accesses only; the emitter derives it). Serial C lowers `ProxyFence` as nothing (one proxy). Not modelled: the opposite hazard (async read then generic write). Tests: `tests/kernel_wgmma.rs` (missing fence traps, another thread's fence does not cover a write, a fence by every writer before the barrier suffices, a bulk-copied tile needs none, checker, text round trip), `tests/kernel_tcgen05.rs`, `unpopped-cpu-c/tests/kernel_wgmma_refused.rs`.

The 32B, 64B and 128B swizzles (`Swizzle::{B32,B64,B128}`) are now built, K- and MN-major, for both statements. The swizzle is `Swizzle<B,4,3>` on the **byte** address: XOR address bits `[4,4+B)` with bits `[7,7+B)`, `B` = 1, 2, 3, read from PTX ISA 9.5 Figures 159-168 as page images (the table, with the figure numbers and the cells that could not be read, is in `docs/design-wgmma-descriptors.md` section 5c). `OperandLayout::element_offset` applies it to the canonical layout (K-major `((8,m),(T,2)):((sT,SBO),(1,T))`, MN-major `((T,s,m),(8,k)):((1,T,LBO),(sT,SBO))`, `s = 2^B`, `T = 8`). Checker rules: a swizzled **K-major** operand takes **no** leading offset (`lbo: None`; the ISA "not used, assumed to be 1"), an MN-major or unswizzled one needs it; the tile start must be a multiple of the swizzle pattern (1024 / 512 / 256 bytes, so the descriptor base offset is 0). Behaviour change: kernels whose layout was refused as swizzled (slice 1) are now admitted; no stored kernel text changes meaning. Breaking only through the same two fields the earlier slices added (the Baracuda emitter crates need the rebuild already named). Tests: the reference product under all three swizzles x {K,MN} pairs at n = 8, 16, 64 for `Wgmma` and the `Tcgen05Mma` pairs, the reference written from the figures' chunk-position rule (`p = s*row + (chunk ^ (row >> (3-B)))`), independently of the implementation's byte XOR; a swizzled layout read as unswizzled is never the reference product; checker rules. Not here: Figure 167 (tf32 K-major) was too small to read and is not needed; the allocation's own base alignment is the emitter's.

The same two fields as `Stmt::Wgmma` (slice 1: `OperandLayout`, `#[serde(default)]` = `RowMajor`) on `Stmt::Tcgen05Mma`, so a struct-literal `Stmt::Tcgen05Mma { .. }` outside the crate no longer compiles (**breaking** for `unpopped-convert`, `unpopped-cpu-c` and the Baracuda emitter crates `baracuda-cuda-emit`, `baracuda-cuda-parse` and `baracuda-cuda-seam`, which follow Unpopped's version and need a rebuild; stored kernel text without the fields still parses). The oracle reads the 128-row `A` tile and the `B` tile through the layouts; the checker applies the `wgmma` rules (no swizzle until slice 2, a leading offset, offsets that are nonzero multiples of 16 within the descriptor field, a constant 16-byte-aligned start, an injective in-allocation layout) with the wider **15-bit leading field** the tcgen05 shared-memory descriptor has (PTX ISA 9.5 9.7.18.4.1). Tests (`tests/kernel_tcgen05.rs`, sharing `tests/support/operand_layout.rs` with the `wgmma` tests): the reference product under four canonical layout pairs at n = 8, 16, 64; a statement told another layout than the one stored gives another product; the checker refusals. Not here: `m = 64` (the tensor-memory data-path layout for it is in figures not yet read), `cta_group::2`, `tcgen05.alloc`.

---

## `0.56.22` — Added: gather and scatter index dtypes I8, U8, I16, U16 and U64 (U58, union row Mojo 49)

A gather or scatter `index_dtype` may now be any integer type: `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64` or `U64` (the plan check was `I32`/`I64`/`U32`; `plan::is_index_dtype` is the one test, used by the plan check and both lifts). The lifted kernels load the narrow index from its own buffer and compare and clamp in `I64` through a widening cast, so no narrow integer leaf is needed. Tests: the gather and scatter agreement tests (oracle vs kernel interpreter) and the cpu-c emit test (oracle vs compiled C) now run all eight index dtypes with each type's extremes, negatives for signed types, one-past and far-out values. A mutation that stops the widening turns the gather test red (`IllegalIntLeaf { ty: I8 }`). Not breaking: nothing that built before changes.

---

## `0.56.21` — Docs: the opaque-tile MMA design note (MSL simdgroup_matrix and CUDA WMMA are one class)

Docs only. `docs/design-opaque-tile-mma.md`: the element-to-thread mapping is unspecified in both Apple `simdgroup_matrix` and CUDA `nvcuda::wmma`, so one statement family serves both; written from primary sources. Nothing is built; Q1 (tensor/tile) is not ruled. No code changes.

---

## `0.56.20` — docs: review records

Documentation only; no code change.

## `0.56.19` — docs: review records

Documentation only; no code change.

## `0.56.18` — docs: review records

Documentation only; no code change.

## `0.56.17` — Docs: the third union re-score evidence for Mojo, Slang, ThunderKittens and Triton (part 2 of 2)

Docs only. The per-survey evidence files of the third union re-score at b21af35c for Mojo, Slang, ThunderKittens and Triton (every not-yet-Yes row with its blocker code and PR estimate), the second half of the set whose first half, the summary `docs/ir-union-rescore.md` and the CUDA, CUTLASS and CuTe files, is part 1. Split at the ~150k-character limit. No code changes.

---

## `0.56.16` — Chore: every `allow` carries a reason (GOV-010: 52 `allow(dead_code)`, 2 `clippy::type_complexity`)

No behaviour change. Each of the 54 `#[allow(..)]` attributes that CodeRipper's GOV-010 flagged now carries a `reason = "..."` saying why the allow is there (test support modules whose items are used by some test binaries and not others, and a return type the type-complexity lint cannot see through). `coderipper check GOV-010` reported 54 findings on `main` and none after this change (see the PR body for the run). Tests, clippy and fmt unchanged.

---

## `0.56.15` — Docs: the third union re-score at b21af35c (coverage 50% to 57%), summary and three evidence files, ROADMAP 6.7 (part 1 of 2)

Docs only. `docs/ir-union-rescore.md` gains the third measurement section (the index (Yes + half Partial) over the 507 of 519 applicable rows, re-scored at b21af35c by seven read-only agents and normalised to the 519 base), and `docs/ir-union-evidence/rescore-2026-11-25/` holds the per-survey evidence (this part: CUDA, CUTLASS and CuTe; part 2 follows with Mojo, Slang, ThunderKittens and Triton, split at the ~150k-character limit, so those four links in the summary resolve once part 2 merges) with every not-yet-Yes row, its blocker code (READY, DECISION, TRIGGER, PATENT, LANE, OUTSCOPE) and its PR estimate. ROADMAP 6.7 points at them. No code changes.

---

## `0.56.14` — U19 walker D2: cuComplex names, pointer parameters of a vector type, macro comments, address-taken scalars, member specialisations, alias arguments

Added (`unpopped-convert`, source-to-source in the walker, no IR change): the `cuComplex.h` names pinned to CUDA 13.3's header text (`cuCaddf`/`cuCsubf`/`cuCmulf` unfused/`cuConjf`/`make_`/`real`/`imag`; `cuCdivf` and `cuCabsf` decline by name); pointer parameters of a vector type (`const float2* z`, `cuFloatComplex*`) read and write lane pairs; a scalar local whose address is taken lives in a Private allocation (the `memset`-through-a-byte-pointer idiom); out-of-class member specialisations of a class template are spliced into its instance; an explicit template call whose argument is a local `using` alias (`f<Acc>(x)`) reads the aliased type.

Fixed: `offset_by` ignored the lane count of a vector pointer, so `p + 1` on a `float2*` moved one scalar instead of one vector; a macro body (and any directive) was cut at its first `/*`, even a closed comment, and is now comment-stripped as C does after line splicing.

Not here: the caller-stated struct layouts and what imports them, including the U38d step 5 vector parameters of inlined functions. The U44 ROADMAP row and the oracle-rounding docs were already on main, so those cherry-picks were empty or kept only their convert-side part.

---

## `0.56.13` — U19 walker D1: named lambdas, half and bfloat16 shuffles, switch, x++ as a value, do-while, the optional-pointer idiom, scalar half intrinsics, double constants

Added (`unpopped-convert`, source-to-source in the walker, no IR change): named lambdas (`auto f = [&](..) -> T {..}`) inline as functions that see the caller's locals; half and bfloat16 values through warp shuffles and `cg::reduce` max/min (as F32, exact); `S x{};` value-initialises a struct; `fmod`/`atan2`/`copysign`/`nextafter` and the `__float_as_int` bit-cast family; `switch` with `break`/`return`/`continue` cases becomes an if chain before the walk; `x++` / `++x` / `x--` / `--x` as a value; `do { } while (c)`; the optional-pointer idiom `(da != nullptr) ? da + off : nullptr`; `CUDART_INF` / `CUDART_NAN` / `CUDART_PI` double constants; the scalar half intrinsics (`__habs`, `__hisnan`, `__hadd`/`__hsub`/`__hmul` and the comparisons, via f32); the `<stdint.h>` limit names; `DBL_MAX` / `DBL_MIN` / `DBL_EPSILON` at double compute.

Not here: the caller-stated struct layouts and what imports them, and the D2 cut (cuComplex, vector parameters, macro comments, address-taken scalars, member specialisations, alias arguments). The U43 ROADMAP row and the CUDART single-precision commit were already on main or in the PR before this one, so those cherry-picks were empty.

---

## `0.56.12` — U19 walker C: C library math names, auto, general for, functors, trait aliases, return inside a loop, F64 literals

Added (`unpopped-convert`, source-to-source in the walker, no IR change): C library math names beyond the frontend table (double `exp`/`log`/`sqrt`, `log1p`, `expm1`, `log2`, `log10`, inverse and hyperbolic trig, `cbrt`, `erf`, `lgamma`, `rint`); `(void)x;` as a statement; `auto x = e;` takes the type of its initialiser; a `for` loop that is not counted lowers to a `while` (`k <<= 1`, `j >>= 1`); a float literal in a double kernel is an f32 value; a trait reached through a local alias (`using DT = Lse<T>; typename DT::Compute`); a functor instance called like a function inlines its `operator()`; namespace-qualified static members and trait types of class instances; a comment among the parameters is not one; the zero of a narrow integer is an I32 zero converted, and walker-made constants are I32 under a narrow integer compute type; `return` inside a loop (or followed by statements) of an inlined function lowers with a result local and a done flag. Each has a test with oracle runs and the mutants that closed their survivors.

Not here: the caller-stated struct layouts and what imports them. The F64 per-op accuracy test and the U42 ROADMAP row were already on main (0.56.9), so those cherry-picks were empty.

---

## `0.56.11` — U19 walker B: function-like macros, static member functions, parenthesised callees, guard return in the last called function, brace-initialised vectors, memcpy into a scalar

Added (`unpopped-convert`, source-to-source in the walker, no IR change): function-like macros expand at their uses; static member functions are called through their struct or class-template instance; a parenthesised function name `(f)(x)` is a callee when it names a defined function; a guard `return` in the kernel's last called function leaves the kernel (needs the warp-uniform checker of 0.56.9; a helper's last call that is not the kernel's last, and a call under an `if`, a `for` or a bare block, are never a kernel exit); a brace-initialised vector local `float4 s = {a, b}` (the rest zero); `memcpy(&x, p, sizeof(x))` into a 4- or 8-byte scalar local, assembled from byte loads; `__low2half`/`__high2half`/`__low2float`/`__high2float`. Each has a test with oracle runs and the mutants that closed their survivors.

Not here: the caller-stated struct layouts and what imports them; a `memcpy` whose source is a struct field read through a layout therefore still declines.

---

## `0.56.10` — U19 walker A: class templates as structs, vector memory, namespace-qualified calls, alias casts, `&a[i][j]`, CUDART constants

Added (all in `unpopped-convert`, source-to-source in the walker, no IR change): namespace-qualified plain calls of a defined function; `(Alias)(x)` is a cast to the alias; `&a[i][j]` of a multi-dimensional array is a flat pointer (U38c); pointers to vector types; CUDART single-precision constants; class templates with explicit arguments instantiate as plain structs, instance keys normalise nested parentheses, trait structs are found by their own name (U38b-1, U38b-4); struct field array extents fold literal arithmetic (U38b-2); arrays of vector types, lane access of vectors in memory and struct fields of vector types (U38b-3); qualifier-only object macros are blanked at their uses; a narrow float parameter makes the compute type float. Each has a test with oracle runs and the mutants that closed their survivors.

Not here: the caller-stated struct layouts (U38d) and everything that imports them. They land in a later cut with the patent lines intact.

---

## `0.56.9` — U19 core: warp-uniform Subgroup collectives, a qualified operation needs f32, the oracle's rounding documented, generate_variants through lower_with

Changed: a `Subgroup`-scope collective may sit under warp-uniform control (`warp = tid >> k`, `tid / 2^k`, `warp == c`, `warp < c`) when the launch states one subgroup size and the block's x extent is a multiple of it; a `Block` barrier or collective never may. The poison of a divergent `Break`/`Continue` ends with its loop. A `Return` before a barrier stays checker-accepted (ROADMAP U41 records what each emitter does with it). Tests: `kernel_warp_uniform` (every accepted and refused form, with oracle runs and the mutants that closed their survivors).

Changed: `check_kernel` refuses a `Qualified` (rounding/ftz/approx) operation whose operands are not f32/f32s by name (`TypeError::IllegalQualifier`); it used to accept what the oracle cannot run (the oracle panicked). ROADMAP U43 records the lift of that refusal. Emitter lanes: no emitter test or source we could read asserted `Qualified` at F64; the plan gate and cpu_c already refused it.

Added: the oracle evaluates an integer `Bitcast` of a float (the `__float_as_int` family); it answered `Unsupported`.

Documented: the oracle rounds once per statement at f64: neither unfused per-operation `float` arithmetic nor a fused multiply-add (`docs/ir-numerics-qualifiers.md` 6b, `oracle/kernel_eval.rs`). A cancellation such as `cuCmulf((x, 1 + 2^-11), (x, 1)).re` with `x = 1 + 2^-12` is `2^-24` in the oracle and in a fused kernel and `0` in unfused f32, and the derived band has `abs: 0`, so an unfused device value is outside it (`oracle_cancellation_band`); fused vs unfused is told apart by IR shape, not by value (an opt-in per-operation mode is ROADMAP U45). ROADMAP U38 to U45 (census walls that need a decision, the Codacy size refactor, constant tables, Return before a barrier, F64 per-op ratings, directed-rounded F64, hypot, per-operation rounding) and the options notes for U38 and U40. The U23 patent guard is described by what it is (the no-annotation rule), and the U38d reading with its re-read triggers is recorded in the private review record.

Fixed: `generate_variants` lowered the base kernel through `lower`, so a backend that refuses LEGACY callers in `lower_with` but whose `lower` serves the old shape was served there (a review of #386); it now goes through `lower_with(.., &CallerCaps::LEGACY)`, as `try_generate` does, with a test and a lower-only control.

CI: the portfolio workflow pin moves from c72a6e03 (0.47.5) to dc45e363 (installs CodeRipper 0.47.15; coderipper main is 0.47.21).

---

## `0.56.8` — `CallerCaps`, `try_generate_with` and a defaulted `Backend::lower_with`: a caller states whether it binds `GeneratedKernel::interface`

A caller can now say what it can do with a lowering's result. `CallerCaps { interface }` (`#[non_exhaustive]`, `LEGACY` the default, `with_interface()` to opt in), `try_generate_with(op, key, backend, &caps)`, and a **defaulted** `Backend::lower_with(plan, caps)` that calls `lower` and ignores `caps`. A backend that can emit a shape needing a caller that binds the interface and the params block overrides `lower_with` and refuses a `LEGACY` caller with the existing `LowerError::UnsupportedPlanShape`, so a caller written before the interface existed is refused instead of mis-bound. Additive: `try_generate` is now `try_generate_with(.., &CallerCaps::LEGACY)`, `generate` and `generate_variants` are untouched, no existing signature or enum changes, and a backend that overrides only `lower` (every in-tree and adopter backend today) behaves identically. The flag is a claim, not a check: Unpopped cannot verify a caller binds what it says it binds. Verified by `tests/caller_caps.rs`: a lower-only backend yields the same kernel (name, source, interface, provenance, words, revision hash) through `try_generate`, `try_generate_with(LEGACY)` and `try_generate_with(with_interface())`, and a control backend that overrides `lower_with` is refused under `LEGACY` and served under `with_interface()`, so the equality test can see a difference when there is one.

`types::infer_ty_in` (the kernel layer: `check_kernel`, the kernel oracle, `lower_kernel` typing) now admits integer `Div` and `Shl`, `Shr`, `BitAnd`, `BitOr`, `BitXor` at any integer type, not only the kernel's compute type, so a float kernel can shift and mask an index and a `U32` kernel can shift a `U64`. The oracle already evaluated them at every integer type; only the type rule refused. `types::infer_ty` (the plan layer) and the plan gate are unchanged, and the logical and float-only operators stay refused on integers. Semantics are the ruled ones (`docs/int-div-shift-semantics.md`), tested at `I8` to `U64` with asymmetric operands and counts past the width. `backend::IntOp` (`#[non_exhaustive]`) gains `Div`, `Shl`, `Shr`, `BitAnd`, `BitOr`, `BitXor`, and the shared lowering routes those nodes to the `int_op` seam by operand type: an emitter that does not spell them now gets a typed decline from the seam, where before a float kernel's integer `Div` was spelled as the compute type's bare `/` (cpu-c compiled it to a program that crashed on a zero divisor). cpu-c spells `Div`/`Shl`/`Shr` at `I32`/`I64`/`U32`/`U64` through its total helpers, the bitwise operators at every width, and declines `Div`/`Shl`/`Shr` at `I8`/`U8`/`I16`/`U16` by name. **This widens what a kernel may contain: emitters that lower kernels (Baracuda CUDA, Vulkane GLSL/HLSL/SPIR-V, Fishstringer Slang, Rockfish HIP, openclownfish OpenCL C) should decline or spell these by name; the semantics note records what was read in three of them.**

- **`unpopped` oracle: `run_launch_lenient(k, args, Leniency)`**, an opt-in that tolerates two things real kernels do on purpose and hardware shrugs off: `zero_shared` (and `shared_pattern`) for reads of shared elements no thread filled, and `same_value_writes` for unordered stores of the **same bits** to one element (shared and global, typed and raw places). A store of a different value, `+0.0` against `-0.0`, and any racing read still trap. `run_launch` is unchanged and strict. `Leniency::{strict, all, with_zero_shared, with_same_value_writes, with_shared_pattern}`.
- **`unpopped` oracle: an integer `Select` takes a comparison as its condition in any compute type** (it was refused in an `f32` kernel: "comparison of a non-integer operand"; the total `%` lowers to one).
- **`unpopped` checker: a load from a `Read` buffer at a uniform index is uniform** for the barrier-uniformity check, **for an entry function only** (a function reached through a `Call` may receive one buffer under two parameters). Flips the pinned over-rejections `rejected_2` and `rejected_4` on purpose. **A kernel the checker refused as `BarrierDivergent` may now pass; nothing it accepted is refused.**
- **`unpopped-convert`: the whole FlashInfer paged-decode kernel lifts** (`LiftContext`, `lift_kernel_in`; `#if` evaluation; `constexpr`, `sizeof`; struct pointer fields; `half2` and vector locals whose address is taken; `cp.async` asm; constant-trip loops; `?:` with a read in an arm; `if`/`else` returns; `static_cast`/`reinterpret_cast`; `nullptr` checks, nullness following pointer aliases; buffer roles derived from use) and runs on the oracle against an `f64` reference (`tests/kernel_body_decode_goal.rs`, a lenient run: see `docs/options-u19-slice5-decode-census.md`).

A kernel language whose entry point is not "a function whose parameters are the buffers" can now say how it differs. `Frontend` gains an optional `entry_model: Option<EntryModelFn>` (`None` by default and for CUDA; `Frontend::with_entry_model` sets it; additive, `Frontend` is `#[non_exhaustive]`), and `unpopped-convert` exports `EntryModel { block, semantics, resources }`, `Resource { name, kind, elem, slot }`, `ResourceKind { StructuredRO, StructuredRW, ConstantBuffer }`, `Semantic { DispatchThreadId, GroupId, GroupThreadId, GroupIndex }` and `EntryModelError` (each `#[non_exhaustive]` with a constructor). The language's crate (fishstringer's `fishstringer-slang-parse` for Slang) reads the entry from its own CST; the walker stays neutral and consumes the model: the **file-scope resources the entry references become the kernel's parameters in slot order** (`StructuredBuffer<T>` a `Read` buffer, `RWStructuredBuffer<T>` a `ReadWrite` one narrowed by the derived roles, a `ConstantBuffer<S>` one `ParamKind::Struct` after them), **a gap, a repeat or a non-zero start in the slots declines**, `[numthreads]` **wins over the context's block** (the caller still supplies the grid; without a launch the entry declines), and each entry parameter must carry a semantic: `uint3 SV_DispatchThreadID` is `blockIdx * blockDim + threadIdx` per axis, `SV_GroupID` is `blockIdx`, `SV_GroupThreadID` is `threadIdx` (all `U32`, three lanes with `.x .y .z`) and `uint SV_GroupIndex` is `x + y * bx + z * bx * by`. `uint` is now a known type name (Slang's `uint32_t`). No IR change. Verified by `tests/kernel_body_entry_model.rs`, which parses with `tree-sitter-slang` and reads the entry with a **test-only** reader (the real one is fishstringer's): a corpus-shaped kernel (two buffers, a constant buffer, a `gid : SV_DispatchThreadID`, an early `return`) runs on the oracle over two blocks with `numthreads` overriding a different context block, group and group-thread ids and the group index over a 2-D block, a 2-D dispatch id, slot order against declaration order, and the six declines; 7 seeded mutants caught.

A by-value struct kernel parameter may have **array fields of scalars** (`struct DimsI32 { int32_t v[8]; }`, the shape of Baracuda's strided kernels, ~67 of its kernel definitions in the census). The array **flattens** to `N` scalar fields of the one `ParamKind::Struct` (`shape.v[0]` .. `shape.v[7]`), laid out consecutively with the element's alignment, which is the C layout of the array byte for byte (`ParamsBlock::of_struct` agrees: eight `int64_t` are offsets 0, 8 .. 56, size 64). A constant index reads the element itself; a runtime index is a `Select(i == 0, v0, Select(i == 1, v1, ... 0))` ladder. **The choice: an index outside `0..N` reads `0`** (C leaves it undefined; a total result is the refinement the integer rules already make). What a consumer sees: a kernel that really indexes out of range reads whatever memory held under C and `0` here, so the two differ exactly there; the lift never traps. An array of more than 64 elements, an array of structs, and an assignment to an element (a parameter is read-only) decline by name. Option B (a new `ScalarExpr` node, an exhaustive-enum break across every emitter) stays held unless an emitter shows the ladder is a measured cost. Also: a counted loop may **count down** (`for (int d = rank - 1; d >= 0; --d)`, `i > b`, `i -= s`): it lowers to a `For` with a negative step (the IR's limit is exclusive, so `>= b` stops above `b - 1`); an unsigned counter does not (in C `i >= 0` on an unsigned never ends). **A bug in this lane's own earlier constant-trip unroller, found by this slice's test and fixed here:** it ran `for (unsigned i = 3; i >= 0; --i)` as the four trips 3, 2, 1, 0 although C never leaves that loop; the counter now wraps in its type, so the loop hits the 64-trip limit and declines, and a bound outside the counter's range declines too. Verified by `tests/kernel_body_param_arrays.rs` (oracle runs: every index 0..3, index 4, -1 and 1000, an unsigned index, constants in and out of range, a strided offset loop against a Rust reference for ranks 0 to 4, nested and float and `int64_t` arrays, the layout, the 64/65 limit, the declines) and `tests/kernel_body_descending_for.rs`.

Also fixed, found by updating a test that had asserted the array decline: a **pointer field of a struct parameter** (`struct P { float* v; }`) was lifted as a scalar `float` field (the parameter path ignored the pointer flag); it now declines by name. This never shipped (struct parameters are new on this branch).

Structs of scalar fields, fixed-size array fields and nested structs lift, **scalarized**: an instance is one scalar local per scalar field and one `Private` allocation per array field (zero-filled, as an uninitialised scalar already starts at zero), nested instances likewise. `S s;`, `S b = a;` and `b = a;` copy field by field (values, never aliases); `s.x`, `s.o[i]` and `s.in.d` read and write; `S&` and `const S&` parameters of inlined functions alias the caller's instance, a by-value `S` parameter copies it. A by-value struct kernel parameter is one `ParamKind::Struct` over its flattened scalar fields (nested names dotted, `cfg.p.a`), its members readable and not assignable. A member function call, a pointer or bit field, an array of structs, a brace initialiser, an unknown member and a struct used as a number decline by name. No IR construct is added. Also: the walker (`kernel_body.rs`, 1748 non-comment lines) is split into `statements`, `declarations`, `expressions`, `places`, `calls` and `structs` modules beside `inline`, `asm` and `pointer` (at the slice-4d commit the largest file was 458 non-comment lines and every method was under 50 lines; later slices grew both: at 6ba67c7c Codacy counts 21 methods over 50 lines (a brace-matched count over `kernel_body*.rs` gives 22: `asm_copy_async` 114, `array_declaration` 93, `constant_for` 88, `call_expr` 82, `scalar_declaration` 79, `call_edits` 73, `lift_preprocessed` 73, `run` 69, `counted_for` 66 and thirteen more of 51 to 60) and the largest walker file is `context.rs` at 763 non-comment lines; ROADMAP U39 schedules the refactor); behaviour is unchanged (the 95 earlier tests pass before and after). Verified by `tests/kernel_body_structs.rs` (oracle runs against Rust references: value-copy semantics, aliasing, array copies including the last element, a param struct run with `KernelArg::Struct`; 9 seeded mutants caught, 1 survived once and its test was strengthened).

A `template <typename T, int N> __global__ void k(...)` lifts once the caller gives its arguments: `LiftContext::with_type("T", "float")` and `with_const("N", 128)`. The substitution is textual, **inside the kernel's own `template` declaration only** (another template in the file keeps its own `T`), whole identifiers only, no line number moves, and the result is re-parsed; the `template <...>` header is blanked. A parameter with a default and no argument takes the default; a parameter with neither, an argument naming no parameter, an argument on a function that is not a template, and a parameter pack each decline by name (a stale instantiation is reported, never ignored). Purely additive: two builder methods and two fields on the `#[non_exhaustive]` `LiftContext`; no IR change. The census (`docs/options-u19-census.md`) put 391 of Baracuda's kernel definitions on this stop. Verified by `tests/kernel_body_templates.rs` (oracle runs against Rust references: type and value arguments with a control instantiation that differs, defaults and an overriding argument, a value used as an array extent and a loop bound, a negative value and a `bool`, and the five declines).

Slice 2: a call with explicit template arguments (`scale<float, 3>(x)`) to a template function defined in the file is rewritten to a call of a **plain instance** (`scale__t0`, the helper textually instantiated with those arguments and appended to the source), one instance per distinct argument list, repeated until none is left (an instance can call another template helper; 16 levels at most). A non-type argument is parenthesised whole (`N + 1` is `((4) + 1)`), a parameter with a default and no argument takes it, and a call whose helper is not a template in the file or whose arguments do not fit (too many, one missing with no default) is left alone and declines at its use. Calls with deduced arguments (`scale(x)`) are not modelled. Verified in the same test file: distinct arguments give distinct instances (3 and 5 differ), the kernel's own arguments flow into the helper's (a control instantiation differs), nested helpers and defaults, and the declines; 5 of 6 seeded mutants caught, the survivor (reusing an identical instance instead of making another) changes only how many instances exist, never a result.

Slice 3: a `void*` (or `const void*`) kernel parameter is a **byte buffer** (`U8` element, rank 1), read through a cast: `static_cast<const T*>(p)` now lifts between pointer types as `reinterpret_cast<const T*>(p)` and `(const T*)p` already did (the same place read as `T`). A bare `void` parameter declines by name. The census (`docs/options-u19-census.md`) put 76 of Baracuda's kernel definitions on this stop. Verified in `tests/kernel_body_templates.rs`: a `void*` holding the bytes of two floats is read back as `[2.5, 4.0]` through the cast on the oracle, the parameter is `U8`, and the bare `void` declines; 3 of 3 applied mutants caught (the fourth could not be applied and is covered by the `U8` assertion).

`LiftContext::with_include(name, text)` (additive: a field and a builder on the `#[non_exhaustive]` context): the caller supplies include files by the **exact name** the source writes (`#include "x.cuh"` or `<x.cuh>`) and the preprocessor splices each one's own preprocessed text where the directive is, so a header's guards, `#pragma once` (spliced once), conditionals, `#define`s and nested includes work. **Nothing is read from disk.** The same name given twice with different text declines; a nest deeper than 16 (a cycle with no guard) declines naming the chain (`a.h -> b.h -> a.h`); an include in an inactive region is not needed. A quoted include the caller did not supply is **named in the decline of anything a file could have defined** (a call, a type, a name), where it was silently dropped before; a `<system>` header is not listed. Every error line is the source's own line (a line inside an include is reported at the `#include`, with the file and line in the text). Also: an explicit template specialisation (`template <> float f<double>(double)`) is matched exactly by a call `f<double>(..)` and no longer hidden by, or mistaken for, the primary (a call that would have silently used the primary's body). Verified by 8 unit tests on the preprocessor and `tests/kernel_body_includes.rs` (5 oracle/decline tests including the `load_as_acc<float>` control, in the shape of Baracuda's `baracuda_dtype_promote.cuh`); 8 seeded mutants caught (splice nothing, splice twice, `#pragma once` ignored, a wrong name resolving, guards broken, a missing include not recorded, lines not mapped, different text accepted). The census (`docs/options-u19-census.md`): Baracuda in guess mode (every template parameter set to `float` / `128`: an upper bound, not real instantiations) lifts 141 of 535 without includes and 146 with them.

Also in this group, each small and mutant-tested (`tests/kernel_body_aliases.rs`, a unit test on the preprocessor): **type aliases** (`using AccT = T;`, `typedef float floatX;`, at file scope or in the function, resolved where a type name is read and followed through chains; with a template argument it follows the caller's), **`static_assert`** (lifts to nothing, since the real compiler already passed it, unless it evaluates false under the caller's arguments, which is reported as a bad instantiation), the **C limit constants** (`INFINITY`, `FLT_MAX`, `FLT_MIN`, `FLT_EPSILON`, `INT_MAX`, `INT_MIN`, `UINT_MAX`, `LLONG_MAX`, `LLONG_MIN`; a file's own constant of the same name wins) and a **backslash-continued preprocessor directive** (`#if defined(A) && \` over several lines, or a multi-line `#define`) read whole instead of truncated at its first line. Census on Baracuda in guess mode with includes (an upper bound): 157 of 535 (was 56 before this branch).

And **local arrays with a brace initialiser** (`int a[4] = {1, 2};`, `float c[3] = {0};`, `= {}`): the listed elements are stored in order and the rest are zero, as C does for a short list; too many initialisers, a nested brace and a non-brace initialiser decline by name (`tests/kernel_body_array_init.rs`, 4 mutants caught). Baracuda guess-mode census 166 of 535 (an upper bound). At the head of this PR, with the stored tool (`docs/u19-census-tool/`): guess mode 253 of 535 kernels (control at the base of the last six slices 205); real instantiations (call sites, specialisations and macro uses give each kernel's arguments) 201 of 535 kernels lift, 748 of 2014 instantiations (37.1%), ALL 130 / MIXED 71 / NONE 232 of the 433 kernels with an instantiation, 102 with none to try (control 163, 472 of 2014, 75 / 88 / 270); every earlier headline in this changelog is a guess-mode upper bound.

And **namespace-qualified struct types** (`baracuda::elementwise::DimsI32 shape` as a parameter or local, resolved by the last segment since structs are collected by short name; `tests/kernel_body_qualified_struct.rs`, the disabled-resolution mutant fails 2 of 3) and the **block subset of cooperative groups** (`cg::thread_block b = cg::this_thread_block();` or `auto`, then `b.sync()` as the block barrier, `b.thread_rank()` as the linear thread index and `b.size()`/`num_threads()` as the block volume; the handle is a name with no IR; tiles, `cg::reduce`, `this_grid` and any other method decline by name; `tests/kernel_body_groups.rs`, 3 of 3 mutants caught).

And the **loop-bound check asks what the loop itself assigns** (was: anything the function assigns anywhere). A triangular loop (`for (j = 0; j < i; ...)` inside `for i`) and a variable set before or between loops lift; a bound the loop body, a nested loop, or the counter's own update changes still declines, and a loop whose body calls a function of the source keeps the function-wide rule (the callee could assign through a reference). `tests/kernel_body_loop_bounds.rs`, 4 of 4 mutants caught (one needed a test for a bound naming the loop's own counter).

And **namespace-qualified explicit template calls** (`baracuda::atomic::add<float>(&dx[i], v)`: the helper is found by its short name, as the walker is namespace-blind, and the call is rewritten to the same plain instance) and **atomics through a pointer that names an element of its base** (`atomicAdd(addr, v)` in a helper whose `T* addr` is bound to `&out[i]`, or `T* p = a + 2;`): a raw byte-offset place of the base's own element type is the element at `offset / sizeof(T)`; a pointer cast to another type still declines (no IR change). `tests/kernel_body_qualified_calls.rs` (6 tests: oracle atomics across threads, an offset pointer into a buffer and into a shared array, a distinct-argument control, the declines); 6 of 6 applied mutants caught.

And **multi-dimensional arrays** (`__shared__ uint8_t smem_A[M_TILE][K_TILE_BYTES];`, `float a[3][4];`, three or more dimensions): one flat allocation of the product of the extents, indexed row-major (`a[i][j]` is element `i * J + j`, each index widened to `I64`), as C lays it out. Every subscript must be given (a row `a[i]` used as a value, or one subscript too many, declines naming the dimension count), and a multi-dimensional array with an initialiser still declines. No IR change. `tests/kernel_body_multidim_arrays.rs` (oracle: private 2-D, a shared tile across threads with a barrier, three dimensions, the declines); 4 of 4 mutants caught.

And **warp tiles and `cg::reduce`** over the IR's existing subgroup collectives (no widening): `cg::thread_block_tile<32> w = cg::tiled_partition<32>(block);` (also `auto`; tree-sitter-cpp parses the typed spelling as a comparison chain, so it is recognised by its text) is a name for the launch's subgroup, which must be **exactly that width** (`LaunchShape::with_subgroup(32, 32)`; another width, or no subgroup, declines naming the call to make). `w.sync()` is a subgroup barrier, `w.thread_rank()` the lane id, `w.size()` the width, `w.shfl`, `shfl_down`, `shfl_up` and `shfl_xor` shuffle collectives, and `cg::reduce(w, v, cg::plus<T>())` (also `cg::greater` for max and `cg::less` for min) a reduce collective whose result every lane receives. A reduce over the block, another operator, another method or another tile width declines by name. `tests/kernel_body_tiles.rs` (oracle: a two-warp sum with lane ranks, max and min, shuffles; the barrier's scope read from the IR); 6 of 6 applied mutants caught.

And **a struct parameter with an array field passed whole** to a helper (`pc_axis_coord(i, shape, axis)` where `shape` is `struct { int32_t d[4]; }` and the helper reads `shape.d[k]` at a runtime index; by value or `const&`): the copy shares the parameter's immutable element locals (an element is never assigned, so sharing is a valid copy), and a helper that writes its copy still declines. `tests/kernel_body_param_arrays.rs` (+2; the oracle reads a real shape and a control shape differs); 2 of 2 applied mutants caught.

A loop whose body calls a source-defined helper no longer falls back to the function-wide assigned set: only names passed to a reference or pointer parameter of a called helper count as assigned inside the loop (a by-value parameter is the callee's own copy). Triangular loops that call helpers (`for j < k` inside `for k`) now lift; a helper that assigns the bound through a reference still declines.

A halving or other non-counted loop whose start or bound is a `const` integer local initialised from the launch's block extent (`const int block_size = blockDim.x; for (int stride = block_size / 2; stride > 0; stride >>= 1)`, the tree reduction) unrolls over its induction variable, as a loop over a literal constant already did. The unrolled IR is valid for the launch it was lifted for. A non-`const` local, or one from a runtime value, still declines.

A counted loop with an inclusive upward bound, `for (int i = lo; i <= hi; ++i)`, lifts as `i < hi + 1` (the mirror of the existing `i >= b` downward form).

`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync` and `__shfl_xor_sync` with an all-ones mask and a width of 32 (given or omitted) lift to the subgroup shuffle collective, the same one a `thread_block_tile` shuffle uses. A partial mask, another width, or a launch whose subgroup is not 32 declines by name.

Hexadecimal integer literals lift (`0xffffffff`, `0x1Fu`, `0xFFll`), typed as C types them: the first of `int`, `unsigned int`, `long long`, `unsigned long long` that holds the value, so `0xffffffff` is an unsigned 32-bit (and `0xffffffff + 1` is 0). A value above `i64::MAX` still declines.

The CUDA conversion intrinsics `__{float,double}2{int,uint,ll,ull}_{rn,rz,rd,ru}` and `__{int,uint,ll,ull}2{float,double}_{rn,rz,rd,ru}` lift to one `Cast` with the rounding the suffix names; float to integer clamps to the integer's range and maps NaN to 0, as the intrinsic does.

The rounding-named single-precision arithmetic intrinsics `__f{add,sub,mul,div,rcp,sqrt,maf}_{rn,rz,rd,ru}` lift to the plain operation in a `Qualified` node with that rounding (so a directed result differs from round-to-nearest by the ulp it should, and the operation is not contracted). A direction the operation does not take (`__frcp_rz`) and the double forms decline.

The CUDA fast-math intrinsics `__expf`, `__exp10f`, `__log2f`, `__logf`, `__log10f` and `__fdividef` lift as the hardware sequences they are (`__expf(x)` is `ex2.approx(x * log2 e)`, `__logf(x)` is `lg2.approx(x) * ln 2`): an `approx` node, which the oracle evaluates within a few ulp of the exact function, the intrinsic's own contract. `__sinf`, `__cosf`, `__tanf` and `__powf` have no approximate form in the IR and still decline.

A counted loop whose test is `!=` (`for (int ii = i_start; ii != i_end; ii += i_step)`) lifts: the direction is the update's, or the run-time step's sign, and the IR's `For` stops when the counter is no longer below (above) the bound. C stops only on reaching the bound, so the two agree wherever the C loop terminates at all; a loop C would never end (stepping past the bound) stops in the IR. An unsigned counter that counts down still declines.

`__half2float`, `__bfloat162float` (exact widening, taking only the 16-bit type they name) and `__float2half[_rn]`, `__float2bfloat16[_rn]` (round to nearest even, overflow to infinity) lift to one `Cast`.

`typename Trait<Args>::member` (and `using Acc = typename AccOf<T>::type;`) resolves through the source's struct templates: the explicit specialisation with exactly those arguments, else the primary template's `using`/`typedef` member. A kernel parameter with a default value (`int max_entries = 0`) is the same parameter.

`Trait<Args>::member` as a value (`TileShape<T>::Br`) reads the struct template's `static constexpr` integer member with a literal initialiser: the explicit specialisation with exactly those arguments (a template parameter bound by `LiftContext::with_type` read as its type), else the primary template. A non-literal initialiser or a missing member declines.

A pointer local that moves (`unsigned char* sp = smem_raw; T* a = (T*)sp; sp += n * sizeof(T);`) lifts: `p += n` / `p -= n` moves the pointer's byte offset (kept in a local) by `n` elements, in straight-line code and in loops, and a pointer made from `p` before the move keeps the old position. Any other assignment to a pointer local (`p = q`, `p *= 2`) still declines.

A `const` or `constexpr` integer local with a value known at lift time (a literal, arithmetic on constants, a trait's `static constexpr` member) is a constant expression where C needs one: an array extent (`static constexpr int kBr = TileShape<T>::Br; __shared__ CT s[kBr];`). A non-`const` local, or one from a run-time value, still declines.

`isnan(x)`, `isinf(x)` and `isfinite(x)` on a float or double lift (`x != x`, `|x| == inf`, `x - x == 0`); an integer argument declines.

An object-like integer macro used in code reads as its integer: `#define QR4_0 2` in a header and `dequantize<QK4_0, QR4_0>(...)`, an array extent `float a[QR4_0]`, an operand. The body is an integer literal or one parenthesised integer expression over macros already defined (`(QK4_0 / (4 * QR4_0))`; the preprocessor's expression evaluator gained `/` and `%`). A macro redefined to another value, `#undef`ed, empty, with an unparenthesised expression body (`1 + 2` would regroup inside `N * 2`) or naming something that is not a macro declines at its use, as before. A local variable of the same name shadows it.

---

## `0.56.7` — `ParamsBlock::of_struct`, derive a struct parameter's layout (ROADMAP U23)

`ParamsBlock::of_struct(&Param)` derives the parameter block of a `ParamKind::Struct` from its fields with the natural C rules (each field aligned to its own size, the block to its widest field, size rounded up; a complex field is a pair aligned to one half), and declines typed (`ParamsBlockError::NotAStruct`, `::Unsized` for `I4`/`U4`/`B1`). Additive; layout only, so the `layout_only_guard` and the U23 patent read are unchanged. Consumers: fishstringer and Baracuda, who set it with `KernelInterface::with_params_block`. Verified by `tests/kernel_params_block_derive.rs` (hand-computed offsets from the C rules, a control per rule).

`lift_kernel(&Frontend, src, name)` walks the CST of one function and builds a `KernelFn`, or declines the whole kernel with a typed `KernelLiftError` (`NotYetLifted` for a later slice, `OutsideIr` for what the IR's own rules refuse, `SyntaxError`, `NoSuchFunction`, `Invalid` when `check_kernel` rejects the result). Covers scalar and buffer parameters, declarations, assignment and compound assignment to locals and buffer elements, `if`/`else`, `while`, counted `for`, `break`/`continue`/`return`, arithmetic, comparisons, `&&`/`||`/`!`/`?:`, casts, and `a[i]` reads (hoisted into `Load`s; a read in a conditionally evaluated operand declines). C's usual arithmetic conversions are made explicit with `Cast`s. C `%` lifts as the total composition ruled 2026-10-31 (`Select(b == 0, 0, a - (a / b) * b)`: sign of the dividend, 0 for a zero divisor and `MIN % -1`). Additive; no IR construct is added. Also fixed: `check_kernel` accepted `Binary(RemTrunc/Rem/Pow/Atan2/Copysign/Nextafter/FmaxIeee/FminIeee)` on integers when the integer was the compute type, though the oracle trapped on it; it now refuses them on any integer type (`TypeError::IntegerOperand`), so checker and oracle agree (`tests/kernel_int_float_only_ops.rs`). Verified by `tests/kernel_body_spine.rs` (each lifted kernel run on the oracle against a Rust reference on distinct data, a decline per construct class, 12 seeded mutants each caught).

Slice 2 adds `lift_kernel_launched(&Frontend, src, name, LaunchShape)`: with the caller's launch shape the walker lifts `threadIdx`/`blockIdx`/`blockDim`/`gridDim` (`.x`/`.y`/`.z`, `U32`), `__syncthreads()` (a `Block` `Full` barrier) and static `__shared__ T name[N];` (a `Shared` allocation). Without a launch each is a typed `NotYetLifted`. Verified by `tests/kernel_body_launch.rs` (launched oracle runs against a Rust reference, all three axes with distinct weights, the missing-barrier control, the declared size; 7 seeded mutants each caught).

Slice 3 adds math calls (only those in the `Frontend`'s `unary_fn`/`binary_fn` tables, so a fast-math spelling such as `__expf` declines rather than lifting as the accurate op; the `f`-suffixed C names compute at `float`) and the CUDA atomics `atomicAdd`/`Max`/`Min`/`And`/`Or`/`Xor`/`Exch`/`CAS` on `&a[i]`, as one relaxed `AtomicRmw` or `AtomicCas` (device scope; block scope on a `__shared__` array), with the old value when the result is used. An atomic in a conditionally evaluated operand, and an address that is not `&a[i]`, decline. Verified by `tests/kernel_body_calls.rs` (oracle runs against Rust references, 6 seeded mutants caught).

Slice 4a adds `#pragma unroll` and `#pragma unroll N` (into `Stmt::For::unroll`; the hint binds the statement right after it and changes no result; any other directive, a zero or non-literal count, or trailing text declines) and `__ldg(&a[i])` as a plain load. Verified by `tests/kernel_body_hints.rs` (5 seeded mutants caught).

Slice 4b adds CUDA vector locals (`float2`/`float4`, `double2`/`double4`, `int2`/`int4`, `uint2`/`uint4`) with `make_<type>(...)`, whole-vector copies, member reads and member writes. They lift **scalarized**, one scalar local per lane (a whole assignment goes through temporaries, so `v = make_float2(v.y, v.x)` swaps), not as IR packed values: the oracle cannot run a packed local (the pinned gap in `tests/kernel_packed.rs`), and a scalarized vector is exact. A pass that re-packs is U15's parked scalarize in the other direction. Vectors in memory decline by name. Verified by `tests/kernel_body_vectors.rs` (6 seeded mutants caught).

Slice 4c-1 adds local arrays (`T v[N];`, `alignas(16) T v[N];`, a literal positive `N`) as `Private` allocations, one copy per thread (needs `lift_kernel_launched`). A multi-dimensional array declines by name; before this a `__shared__ T t[2][2]` lifted silently as a one-dimensional array of 2, a wrong kernel. An array initializer declines. Verified by `tests/kernel_body_arrays.rs` (each thread sees its own array; 4 seeded mutants caught, 1 survived once and its test was tightened).

Slice 4c-2 inlines calls to functions defined in the same source (`__device__` helpers): a by-value scalar parameter is a fresh local holding the converted argument (so assigning it does not reach the caller), a `T&` parameter is the caller's own local (so it does), the callee sees none of the caller's locals, and a `return` is allowed once, as the callee's last statement, with a value iff the function is not `void`. Recursion, an earlier or nested `return`, a pointer or struct parameter, a reference to something that is not a same-typed local, and an argument count mismatch decline by name. Verified by `tests/kernel_body_inline.rs` (oracle runs against Rust references; 6 seeded mutants caught, one equivalent: the recursion check and the depth limit decline with the same message).

Slice 4c-3 adds `asm volatile` from a **closed table of PTX templates**: `ex2`/`lg2`/`rcp` `.approx[.ftz].f32` lift to `Qualified(Exp2|Log2|Recip, Numerics { approx: true, ftz })` (so an approximation never lifts as the accurate operation), `shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff` with `"=f"(y) : "f"(x), "r"(lane_mask)` lifts to a `Subgroup` XOR shuffle (a `Collective` declares its result, so the walker shuffles into a fresh local and assigns it), `cp.async.commit_group` and `cp.async.wait_group N` to `AsyncCommit`/`AsyncWait`, `griddepcontrol.wait`/`.launch_dependents` to the grid-dependency statements. Any other template, a partial member mask or a width other than `0x1f`, or a non-literal wait count declines with the template text. A scalar `T x;` with no initializer now lifts and starts at zero (C leaves it indeterminate until written, so reading it first is undefined; vectors still need an initializer). Verified by `tests/kernel_body_asm.rs` (an `approx` node's oracle value within 4 ulp of the exact result, an XOR shuffle on a launched oracle kernel, 10 seeded mutants caught, 2 survived once and their tests were added).

---

The walker models a C pointer as a base (a buffer parameter or an allocation), a pointee type and a byte offset (an `I64` expression), as ruled for U19 (pm-kernels, Q6): the IR still has no pointer value, and every dereference is lowered to `Place::Raw` or `Place::AllocRaw`. Pointer names, `p + i`, `i + p`, `p - i`, `&p[i]`, `(T*)p` (the same bytes read as another type), `*p`, `p[i]`, pointer locals (`T* q = <pointer expression>;`) and `T*` parameters of inlined functions lift. A pointer local's offset is evaluated into a fresh local at its declaration, so a later change to a variable its expression named cannot move it. `__ldg(p + i)` lifts as a plain load. A pointer that must survive as a value (reassigned, used as a scalar, a pointer difference), an implicit pointer conversion and an atomic through a pointer decline by name. A plain `a[i]` of a buffer or `__shared__` array keeps its typed `Logical`/`Alloc` place. `half` and `nv_bfloat16` are now type names. Verified by `tests/kernel_body_pointers.rs` (byte-level type punning and a shared array carved by a cast, oracle runs against Rust references, 7 seeded mutants caught).

## `0.56.6` — docs: ROADMAP E3 row points at fishstringer, owner corrected

ROADMAP row E3 named `dtype_lowering_coverage.rs:162-193` as if it were in this repo. The 9 `NotYet` cells live in fishstringer's `fishstringer-slang-emit` tests (16 `NotYet` hits at fishstringer origin/main, verified by pm-kernels 2026-11-21); Unpopped has no Slang crate. Owner is now fishstringer, trigger unchanged. Docs only.

`oracle::scalar_ops::lgamma` computed `inf - inf` at `+inf` (NaN; C `lgamma(+inf)` is `+inf`), returned a large finite value near a negative integer where C has a pole, and was off by ~1e-15 at 1 and 2. It now follows C99 Annex F.9.5.3: `+-inf`, `+-0` and negative integers give `+inf`, NaN stays NaN, `lgamma(1)` and `lgamma(2)` are `+0`. Found by openclownfish's device test (RTX 4070 Laptop, `device_agrees_float_transcendental.rs`). Pinned by `oracle::scalar_ops::lgamma_special_values`.

`Place::Raw { buffer, byte_offset, elem }` names the `elem`-typed value at a byte offset into a buffer parameter's storage, taken by `Load`, `Store`, `MaskedLoad` and `MaskedStore`; no new `Stmt` or `ScalarExpr` variant, and `Place` is non-exhaustive, so this is additive. Byte 0 is the view's first element, shape and strides are ignored, `elem` need not be the buffer's type. `check_kernel` applies the buffer's role and refuses `Raw` in atomics, async copies and the matrix/barrier statements by name, and refuses an `elem` that is not a whole number of bytes. The interpreter traps a misaligned offset (`KernelTrap::MisalignedAccess`, new) and an out-of-range access (`OutOfBounds`) and logs every buffer element the bytes touch for the race detector (conservative: two threads writing different bytes of one wider element are reported). `types::raw_access_bytes` is new. Verified by `tests/kernel_raw_place.rs` (distinct-byte data, width pun, view origin, alignment, bounds, role, race coverage). `docs/options-u9c-pointer-values.md`, the private review record U9c section.

Also (slice 2): `Place::AllocRaw { alloc, byte_offset, elem }`, the same access into a `Shared` or `Private` allocation (`Constant` and `Tensor` refused); an element counts as stored only once a store covers all of its bytes. `CopyAsync` takes a `Place::Raw` source (`elems` values of the place's type from consecutive bytes, aligned to one value, bounds-checked and logged for the race detector); a raw or `AllocRaw` destination is declined by name. `unpopped-cpu-c` declines both raw places by name (its C ABI has no storage length to bound them). Verified by `tests/kernel_alloc_raw_place.rs`, `tests/kernel_async_copy_raw.rs` and `unpopped-cpu-c/tests/kernel_raw_place_refused.rs`.

---

## `0.56.5` — the oracle's F64 atanh is accurate near -1 (bug fix)

`UnaryOp::Atanh` at `F64` used `f64::atanh`, which is `0.5 * ln_1p(2x / (1 - x))` and cancels for `x` near -1: 1172 ULP off at `x = -0.999956949180724`, 1290 at `-0.99995695`, 37618 at `-0.999999`, while the same magnitudes positive were exact. Every emitter's ULP claim for `F64` `atanh` is measured against this oracle, so it inherited the error (openclownfish reported a device result 20 ULP from the oracle on NVIDIA). The oracle now evaluates `atanh(|x|)` and restores the sign, since `atanh` is odd (NaN, +-0, +-1 and out-of-domain values unchanged). Values change for negative `x` near -1; anything pinning the old oracle values there was pinning the error.

Verified: `tests/oracle_atanh_f64_accuracy.rs`, red first (1172 ULP, the reported figure), against correctly rounded 80-digit `Decimal` values; `asinh` and `acosh` swept over 20000 points the same way, worst 2 ULP, no change.

`try_build_plan` panicked on a Scan whose streamed input is not contiguous (a transposed or row-strided view) or whose operands break the other layout rules (reversed, broadcast, a non-dense output), which KISS-EMIT 6.8-0004 forbids for any `(OpDef, structure_key)`. `validate_scan` now returns `PlanError::InadmissibleOpInCell` for those, hoisted into `try_build_plan` as `check_row_reduce` is; RowReduce already declined. The checks on the `OpDef` itself (arity, axis in range, expression legality) remain author-error backstops. A strided Scan or RowReduce is still unsupported (ROADMAP E20, demand-gated). Reported by rockfish; the census (`adversarial_input_panic_census.rs`) has no Scan input, so it never saw it.

Also typed now, because a caller's `(OpDef, structure_key)` pair reaches them: a Scan whose cell has the wrong operand count, an axis outside the cell's rank, and a running `Mean` at a non-float dtype. Scan joined `adversarial_input_panic_census.rs` (two ops, 448 inputs): measured first, all 448 panicked; now 0 panicked, `KNOWN_DECLINED` 1716 -> 2164.

Verified: `tests/plan_gate_strided_scan.rs` (transposed, row-strided, reversed, broadcast, non-dense output, axis, operand count, integer Mean; a dense control and a float-Mean control plan), run before and after (panics, then declines); each of five gates turned back into an `assert!` is caught by that test or the census. Gap: the census cell has three operands, so its one-input Scans decline at the operand count and never reach the layout checks; the dedicated test covers those.

`tests/kernel_packed.rs` shows that `Extract` of a `Pack`, of a lane-wise `Add` over two `Pack`s and of a `BitcastPacked` already evaluates inside a kernel body, lane 0 least significant, and pins the one gap: a packed local passes `check_kernel` but the interpreter traps `Unsupported("packed value")`. The ROADMAP U15 row is corrected (it listed all kernel-interpreter packed support as open). No behaviour change.

New `CallArg::Struct(Vec<ScalarExpr>)` (the enum is `#[non_exhaustive]`) passes a struct by value to a callee's `ParamKind::Struct` parameter: one expression per field, in the callee's field order, each of the field's type. `check_module` refuses a wrong field count, a field of another type, and a scalar passed for a struct (`KernelError::CallArgMismatch`); the oracle binds each field to the callee's field local, rounding a float to the field's type as a scalar argument is; a barrier-reaching callee needs every struct field uniform (`BarrierDivergent`). `unpopped-cpu-c` still refuses a struct argument by name ("a call argument and its parameter differ in kind"), so no emitter lowers this yet.

Verified: `tests/kernel_call_struct.rs` (fields are `a * 10 + b`, so a swapped order shows); seeded mutants (reversed field order, uniformity ignoring struct fields, type check dropped, count check loosened) each applied and caught; baseline green after each restore.

Not built: `params_block` derivation, emitter lowering. Layout only: no storage location is chosen per thread set.

An `Extent::Param(local)` allocation may now be sized by an integer field of a `ParamKind::Struct` parameter, as well as by a scalar parameter. `check_kernel` accepts an integer-typed field and still refuses a float or unbound one (`KernelError::AllocExtent`); `run_launch` reads the extent from the matching `KernelArg::Struct` field and keeps its `ArgMismatch` for a non-positive or non-integer value. `DynamicShared` gains `size_field: Option<usize>` (additive; the type is `#[non_exhaustive]`): `size_param` is the struct parameter's index and `size_field` the field's index, `None` for a scalar parameter. cpu-c still declines any struct parameter by name, so no emitter lowers this yet.

Verified: tests in `tests/kernel_struct_extent.rs` (the count sits in the second field so a first-field read fails); seeded mutants (first-field read, `size_field` dropped, float accepted, parameter index fixed at 0) each caught, the last by `kernel_interface`; baseline green after each restore.

Not built: a struct field as a grid dimension, `params_block` derivation, a struct `Stmt::Call` argument, emitter lowering. Layout only: no storage location is chosen per thread set, and baracuda/fishstringer emitters must not pick one either (the driver/compiler doing it is not ours).

`GridDim::Param` and `GridDim::CeilDiv` may now name an integer field of a `ParamKind::Struct` parameter, as well as a scalar parameter. `check_kernel` accepts an integer-typed field and still returns `KernelError::BadLaunch` for a float or unbound one; `run_launch` resolves the grid from the matching `KernelArg::Struct` field and keeps its `ArgMismatch` for a missing, non-integer or non-positive value. No type changes. cpu-c refuses a grid extent that names no scalar parameter, so it still declines by name and no emitter lowers this yet.

Verified: `tests/kernel_struct_grid.rs` (the count sits in the second field); seeded mutants (scalar-only lookup, first-field read, float accepted) each applied and caught; baseline green after each restore.

Not built: `params_block` derivation, a struct `Stmt::Call` argument, emitter lowering. Layout only: no storage location is chosen per thread set.

---

## `0.56.4` — `ParamKind::Struct`, struct-typed scalar parameters (additive, ROADMAP U23 slice 1)

A kernel parameter can now be a group of scalar fields (`ParamKind::Struct { fields: Vec<StructField> }`, `Param::structure`, `StructField`), each field readable as its own local exactly as a `Scalar` is; the oracle takes the values as `KernelArg::Struct(Vec<KernelArg>)`. Additive: `ParamKind` and `KernelArg` are `#[non_exhaustive]`. The type describes a layout only; `kernel_interface::layout_only_guard` now names its fields too, so a thread-set, memory-kind or copy-count annotation cannot be added without stopping the build. `unpopped-cpu-c` declines it by name. **Not in this slice:** `KernelInterface::params_block` is not derived from a struct, no emitter lowers it, a struct field cannot yet be an allocation extent or a grid dimension, and `Stmt::Call` takes no struct argument. Verified by `tests/kernel_struct_param.rs` (6 tests) and `unpopped-cpu-c/tests/kernel_struct_param_refused.rs`; seeded mutants (field values reversed, field locals not declared, arity check loosened) each failed the suite. Owners of emitters: do not pick a storage location per thread set either; where a driver or compiler does, it is not ours.

---

## `0.56.3` — docs: U23 review and a compile-time layout-only guard on Param, ParamKind and ParamsBlock

Groundwork for ROADMAP U23 (struct-typed scalar parameters); the `ParamKind::Struct` variant itself is not in this change. The review is recorded privately. `kernel_interface::layout_only_guard` destructures `Param`, `ParamKind`, `ParamsBlock` and `ParamsBlockField` with every field named and no wildcard, so a thread-set, memory-kind or copy-count annotation cannot be added without stopping the build (a seeded `threads` field failed it). ROADMAP gains a watch row for a later re-check. Tests only; no public API change.

---

## `0.56.2` — 8- and 16-lane packed values within 128 bits, type rules (ROADMAP U15 slice 1)

`Pack` and `BitcastPacked` accept 8 and 16 lanes when the lanes fit 128 bits (8 lanes of at most 16 bits, 16 lanes of 8 bits); `BadLanes` is returned otherwise (a wider 8/16-lane pack, or any other count). Additive: 2 and 4 lanes keep their rule and no enum changes. The type rules are built, and the oracle already evaluates an 8-lane `Extract`/`Bitcast` and a 16-lane `Pack` lane (a unit test in `oracle.rs`, with high-bit data, fails when the lane shift or mask is mutated). Verified by two tests in `tests/packed_values.rs`, each failed by a seeded mutant (lane set back to 2/4; width check removed).

---

## `0.56.1` — docs: decline list for the barrier and wgmma-wait statements, rustdoc notes

Board 453 ruled option A plus an emitter-decline rule (CireSnave 2026-11-16): `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit` and `WgmmaWait` are NVIDIA only, and `docs/parser-emitter-ownership-map.md` section 10 tabulates them (other manufacturers decline by name). Docs and rustdoc only; `cargo doc -p unpopped` builds, no tests run.

The README said `unpopped-slang` was published 0.1.0 to 0.35.3; crates.io shows 0.35.4 (2026-11-10). Checked against the crates.io API on 2026-11-16.

---

## `0.56.0` — **BREAKING**: `Stmt::GridDepWait` and `Stmt::GridDepLaunchDependents` (programmatic dependent launch, `griddepcontrol.wait` and `.launch_dependents`; ROADMAP U17)

`Stmt` is exhaustive, so the two new unit statements break every downstream `match`. `GridDepWait` blocks a thread until every prerequisite grid of the launch has completed and its writes are visible; `GridDepLaunchDependents` tells the hardware that dependent grids may begin to launch once every block of this grid has executed it or exited. A single launch has no prerequisite grid, so the oracle and `unpopped-cpu-c` run the wait as a no-op and the hint as nothing, and the checker accepts both anywhere (including under divergent control flow). **Not modelled, and so not to be counted as covered:** the cross-grid rule (what a dependent grid may read; that the wait makes the prerequisite's writes visible), the trigger-when-every-block-has-executed-it-or-exited rule, which grids are prerequisites (a host stream attribute or graph edge, not a property of the kernel) and the opt-in launch attribute. Migration: add an arm that lowers the wait to `griddepcontrol.wait;` and the hint to `griddepcontrol.launch_dependents;` (`sm_90`), or decline naming the statement; no existing kernel contains them. Verified: `tests/kernel_grid_dep.rs` (4 tests: a kernel with the statements computes what it does without them, with a control showing the harness sees a different result; divergent control flow; JSON round trip; two seeded mutants of the oracle and the checker, both killed). Not verified: no hardware ran `griddepcontrol` (the semantics are from recalled PTX and the public CUDA programming guide's description of programmatic dependent launch; the development GPU is sm_89, and sm_90 would verify them).

---

## `0.55.3` — docs

Corrects two records without changing code. The `0.47.6` heading named only the tests-only entry (the attention-backward C differential), but #365's stamp had consumed two fragments into it, so the U22 paragraph (`LaunchShape::grid_dims`; `GridDim::Static`, `Param`, `CeilDiv`) read as absent from the CHANGELOG; the heading now names both. And the publish-prep text (`0.55.2`) said the earlier hits 22 were NEEDS REVIEW; they, and hit 23, are already ruled A by CireSnave (boards 431, 434), so the sweep and the `0.55.2` entry now say so. When a stamp consumes two fragments the heading must name both.

---

## `0.55.2` — docs

Four reviews the earlier entries recorded as "not run" are now recorded privately. No code change.

**What is and is not verified (stated once, also in the README).** The semantics of `mbarrier`, `wgmma`, `tcgen05`, `CopyBulk` and named barriers are modelled from recalled PTX with no second source and have not run on hardware; each is an oracle model, not a hardware-verified statement. The development GPU is an RTX 4070 (sm_89), which cannot run `wgmma` or TMA bulk copies (sm_90) or `tcgen05` (sm_100); an sm_90 part (H100/H200) would verify `mbarrier`, `wgmma`, `CopyBulk` and named barriers, and an sm_100 part (B200) `tcgen05`.

---

## `0.55.1` — CI: move the portfolio workflow pin to CodeRipper 0.47.5

The `portfolio.yml` call in `.github/workflows/verify.yml` moves from the 0.43.49 SHA to `c72a6e03479d914de8ea8a73609ba73e93a0de92` (0.47.5). `migrate-rule-ids.py --dry-run` reported nothing to migrate: this repo names no old rule ids. No code change. `.coderipper.toml` gains `none = ["pure"]`: 0.47.5 reports EFX-001 as "not run" (a gate failure) when no component is tagged pure, and none is.

---

## `0.55.0` — **BREAKING**: `BarrierKind::Named` and `NamedArrive` (named barriers, `bar.sync` / `bar.arrive`) and `KernelError::NamedBarrierUnsupported` (ROADMAP U4 S6b-2)

`BarrierKind` is `#[non_exhaustive]`, but the new `KernelError::NamedBarrierUnsupported` variant breaks every exhaustive downstream `match` on the exhaustive `KernelError`: `Stmt::Barrier { scope: Block, kind: BarrierKind::Named { id, count } }` is `bar.sync id, count` (arrive, then wait until `count` threads have arrived) and `NamedArrive { id, count }` is `bar.arrive` (arrive without waiting). `id` is 0 to 15, `count` is a positive whole number of 32-lane warps within the block, the participants are whichever threads reach the barrier (so it may sit under thread-dependent control, which a full barrier may not), and threads that disagree on `count` are `KernelTrap::BarrierMismatch`. Every arrival is a release-class access ordered before every later wait on the barrier (an acquire, taken when the waiter runs on), so a producer warp group and a consumer warp group hand a tile over with no race and an overwrite that skips the consumers' release is a `DataRace`; a barrier that cannot open leaves its waiters in `KernelTrap::MbarrierDeadlock`. New `KernelError::NamedBarrierUnsupported` (a scope other than `Block`, an id above 15, a count that is not whole warps within the block). The serial C refuses named barriers. **Not modelled:** a participant set that splits a warp (the oracle counts threads), and the order of a named barrier against a full `Block` barrier. Verified: `tests/kernel_named_barrier.rs` (6 tests; written before the code; the first run was green after the oracle landed, so seeded mutants were run: see the PR). Not verified: the semantics are from recalled PTX `bar.sync`/`bar.arrive` text, no second source.

---

## `0.54.1` — docs

---

## `0.54.0` — **BREAKING**: `Stmt::Tcgen05Mma`, `Tcgen05Commit`, `Tcgen05Ld` and `MemorySpace::Tensor` (ROADMAP U7 S5)

`Stmt` and `KernelError` are exhaustive, so `Stmt::Tcgen05Mma { n, ab, acc, a, b, d, d_col, scale_d }`, `Stmt::Tcgen05Commit { bar }`, `Stmt::Tcgen05Ld { src, col, count, dst }` and `KernelError::Tcgen05Unsupported` break every downstream `match`; `MemorySpace` is `#[non_exhaustive]` and gains `Tensor` (tensor memory: one instance per block, declared as `128 * columns` 32-bit elements, cell `(lane, column)` at `lane * columns + column`; an ordinary load, store or atomic on it is a checker refusal). One thread issues a `tcgen05.mma`: a 128 x 16 `A` tile times an `n x 16` `B` tile (16-bit float, K-major, row-major `Shared` places) into the `128 x n` block of a tensor allocation from column `d_col`, row `m` in lane `m`, with `scale_d` choosing overwrite or accumulate; products are exact in `f64`, summed in ascending `k` and rounded once to `F32`, as for `Stmt::Mma`. The oracle reads the tiles and writes `D` at issue as logged accesses by the issuing thread, `Tcgen05Commit` is a release-class `mbarrier` arrival, and `Tcgen05Ld` (the `32x32b` shape) reads lane `32 * (warp % 4) + lane` of the warp's quadrant into a `Private` array, so a reader that has not acquired the barrier the issuer committed on is a `DataRace`. **Not modelled, and so not to be counted as covered:** instruction and shared-memory descriptors and swizzle modes (no ISA text was read), `tcgen05.alloc`/`dealloc` (allocation is static), tensor-memory `A`, `cta_group::2` pairs, transposed operands, 8-bit/`tf32`/sparse/block-scaled kinds, half-precision accumulate, `tcgen05.st`/`cp`/`shift`/`wait`, the other `ld` shapes, and the ordering of an in-flight product against a later one. The serial C refuses the statements. Verified: `tests/kernel_tcgen05.rs` (6 tests, the reference product and the lane mapping written in the test, independent of the oracle; written before the code, first run green once the oracle landed, so seeded mutants were run: see the PR). Not verified: the lane mapping, the `D = A.B + C` contract and the `32x32b` quadrant rule are from recalled PTX text with no second source read.

---

## `0.53.0` — **BREAKING**: `Stmt::Wgmma`, `WgmmaCommit`, `WgmmaWait` and `Scope::Warpgroup` (ROADMAP U7 S4, option A)

`Stmt` and `KernelError` are exhaustive, so `Stmt::Wgmma { n, ab, acc, a, b, d, scale_d }`, `Stmt::WgmmaCommit`, `Stmt::WgmmaWait { pending }` and `KernelError::WgmmaUnsupported` break every downstream `match`; `Scope` is `#[non_exhaustive]` and gains `Warpgroup` (4 consecutive 32-lane subgroups; a `Barrier` of that scope waits for exactly those threads). The model is a minimal `wgmma.mma_async.m64nNk16`: 16-bit float inputs (`F16`, `Bf16`), an `F32` accumulator, `n` a multiple of 8 up to 256, both tiles K-major and row-major in `Shared` allocations, and the `D` fragment in the PTX `m64nNk16` thread layout in a `Private` array of `n / 2` elements. The 128 threads issue it together; the operand tiles are read at issue (ordinary logged reads, so a missing barrier is a `DataRace`) and the result lands at the `WgmmaWait` that covers the group a `WgmmaCommit` closed. Products are exact in `f64`, summed in ascending `k` from `C` (or from zero when `scale_d` is 0) and rounded once, as for `Stmt::Mma`. **Not modelled, and so not to be counted as covered:** shared-memory matrix descriptors and swizzle modes (there was no ISA text to check them against), register-resident `A`, transposed operands, 8-bit, `tf32` and sparse inputs, a half-precision accumulator, and trapping a read of `d` before its wait (it returns the old value). The serial C refuses the statements. Verified: `tests/kernel_wgmma.rs` (6 tests, the reference product and the fragment layout written in the test, independent of the oracle; written before the code; the first run was green after the oracle landed, so seven seeded mutants were run and all killed: row term of the layout, `scale_d` ignored, wait off by one, empty commit, warp stride, block-size rule, warpgroup size). Not verified: the fragment layout and the `D = A.B + C` contract are from recalled PTX text with no second source read.

---

## `0.52.0` — **BREAKING**: `Stmt::For` unroll hint and the `Stmt::CopyAsync` valid-count, cache and L2-prefetch fields (ROADMAP U18, U13)

Two new fields on existing statements, batched so emitters break once. `Stmt::For` gains `unroll: Unroll` (`None`, `Full`, `Count(n)`; non-semantic, an emitter may ignore it, `Count(0)` is refused by the checker as `KernelError::UnrollUnsupported`). `Stmt::CopyAsync` gains `valid: Option<ScalarExpr>` (`cp.async ... src-size`: the first `valid` elements are read and the rest of the destination is **zero-filled**; `0` reads nothing, so a predicated-off copy may point out of range; above `elems` is a trap), `cache: CacheHint` (`Auto`, `All` for `.ca`, `Global` for `.cg`, which the checker holds to 16 bytes) and `l2_prefetch: Option<u32>` (64, 128 or 256). All three default when absent in serialised kernels (`#[serde(default)]`), so older JSON still reads. The oracle and the serial C implement `valid` (zero fill, no read at 0); both ignore the hints. Built in the same pass: nothing else; `cuda::pipeline` stage objects stay a recipe, not a node. Verified: `tests/kernel_unroll_copy_forms.rs` (7 tests, written before the code; the first run was green after the oracle landed, so five seeded mutants were run and all killed: nonzero fill, `valid` ignored, no `.cg` size check, loose upper bound, no zero-count refusal) and a cpu-c differential case in `kernel_async_copy_emit_agrees.rs`. Not verified: the C differential tests run only in CI (no C compiler on the authoring box). `U36` is not in this change.

---

## `0.51.0` — **BREAKING**: `Stmt::CopyBulk`, a 1-D bulk copy that completes on an mbarrier (ROADMAP U8c slice 2)

`Stmt` and `KernelError` are exhaustive, so the new `Stmt::CopyBulk { dst, src, elems, bar }` and `KernelError::BulkCopyUnsupported` break every downstream `match`. It models `cp.async.bulk` global to shared with `mbarrier::complete_tx::bytes`: the copy is a multiple of 16 bytes, the oracle lands the data at issue (a logged `Shared` write by the issuing thread) and then completes its bytes on the barrier as a release-class access, so a consumer that `MbarWait`s sees the tile and one that does not is a `DataRace`; announced bytes that never land leave the phase open (`MbarrierDeadlock`). The checker refuses a non-`Shared` destination or barrier, a non-global source, mismatched element types, a barrier whose elements are not 64 bits, and a size that is not a multiple of 16 bytes. `unpopped-cpu-c` refuses the statement (it cannot block a thread on a barrier). Tensor-map (descriptor) copies are a later slice. Verified: `tests/kernel_copy_bulk.rs` (6 tests, written before the code; the first run was green after the oracle landed, so four seeded mutants were run and all killed: no `complete_tx`, half the bytes, data not landed, relaxed instead of release) and the cpu-c refusal test. Not verified: the C differential tests run only in CI (no C compiler on the authoring box); the instruction semantics are from recalled PTX text, with no second source read.

---

## `0.50.0` — **BREAKING**: `Stmt::MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `KernelError::MbarrierUnsupported`, `KernelTrap::MbarrierMisuse`/`MbarrierDeadlock` (ROADMAP U8c slice 1)

The `mbarrier` object (PTX `mbarrier.init`, `arrive` with `expect_tx`, `complete_tx`, `try_wait.parity`) as four statements over an element of a `Shared` 64-bit allocation: no new allocation kind or element kind. The oracle keeps the arrival count, pending arrivals, transaction count and phase per block; a wait blocks its thread until the phase of that parity has completed and the scheduler wakes it when another thread's arrival completes the phase; a block where nothing can run is `KernelTrap::MbarrierDeadlock`, a use outside the contract (never initialised, count below 1, parity not 0 or 1, more arrivals than pending) is `KernelTrap::MbarrierMisuse`. Arrive and `complete_tx` are release-class atomic accesses at `Block` scope and a successful wait is acquire-class, so the existing release/acquire edge model orders what the producer wrote before it arrived (a store after the arrival is still a `DataRace`). The checker (`MbarrierUnsupported`) needs a `Shared` allocation of 64-bit elements and integer operands.

**Who is affected:** `Stmt`, `KernelError` and `KernelTrap` are exhaustive, so a visitor, emitter or trap-matcher that names every variant needs the new arms. `unpopped-cpu-c` **refuses** the statements (a wait blocks a thread until another arrives and the serial C runs a block's threads one after another); a vendor emitter lowers them to `mbarrier.*` PTX or refuses them as a gap. Not modelled: cluster-scope and remote arrivals, `try_wait` timeouts, reading the barrier word as data, and the TMA copy that calls `complete_tx` (U8c's remaining slices). The phase rule is from a recalled reading of the PTX ISA, not re-read for this change (options note S3).

Verified by `tests/kernel_mbar.rs` (nine tests: a consumer that blocks and is woken sees the producer's data without a race; a store after the arrival is a `DataRace`; an unfinished phase is a deadlock; two-arrival completion; parity alternation; parity 1 passing on a fresh barrier; the transaction count holding the phase open; misuse traps; checker refusals; four seeded mutants of the oracle (release order dropped, parity test inverted, tx ignored, acquire order dropped) each failed at least one test) and `unpopped-cpu-c/tests/kernel_mbar_refused.rs` (the refusal and its control).

---

## `0.49.0` — **BREAKING**: `Stmt::MatrixStore` (`stmatrix`), `KernelError::MatrixStoreUnsupported` (ROADMAP U8b slice 2)

`Stmt::MatrixStore { count, trans, dst, src }` is the inverse of `Stmt::MatrixLoad` (0.48.0): a 32-lane warp holds fragments of `2 * count` 16-bit elements in a `Private` allocation and the lanes `8t + r` write row `r` of tile `t` (8 contiguous `Shared` elements) at their `dst` address; `trans` stores the transposed tile. It is a rendezvous (reached in uniform control by the whole warp); the writes are ordinary logged `Shared` writes by the supplying lane, ordered by the next barrier. Checker: subgroup exactly 32, `count` 1, 2 or 4, `Shared` 16-bit place, `Private` fragment of `2 * count` elements of the same type, else `KernelError::MatrixStoreUnsupported`.

**Who is affected:** `Stmt` and `KernelError` are exhaustive, so an emitter or visitor that matches every variant must add the new arms (`unpopped-cpu-c` spells it as a block-level construct between two thread loops; a vendor emitter may refuse it as a gap). Migration: add a `MatrixStore` arm that lowers to `stmatrix.sync.aligned.m8n8` (`sm_90`) or refuses.

Verified by `tests/kernel_matrix_store.rs` (tile contents for 1, 2, 4 tiles plain and transposed against `(row, col) -> (lane, element)` formulas written from the PTX description; the race without a barrier; the checker's refusals; two seeded mutants of the oracle's mapping were caught) and `unpopped-cpu-c/tests/kernel_matrix_store_emit_agrees.rs` (the compiled C agrees with the oracle: runs only in CI, this box has no C compiler). The `stmatrix` row-address rule (lanes `8t..8t+7` supply tile `t`) is by symmetry with `ldmatrix`, not from the ISA text.

---

## `0.48.0` — **BREAKING**: `Stmt::MatrixLoad` (`ldmatrix`), ROADMAP U8b slice 1

New statement `Stmt::MatrixLoad { count, trans, src, dst }`: a warp loads 1, 2 or 4 8 x 8 tiles of 16-bit elements from `Shared` memory, lane `8t + r` supplying the address of row `r` of tile `t`, and lane `l` receiving per tile row `l / 4`, columns `2 * (l % 4)` and `+ 1` (with `trans`, rows `2 * (l % 4)` and `+ 1`, column `l / 4`) into a `Private` fragment of `2 * count` elements. Breaking because `Stmt` gains a variant and `KernelError` gains `MatrixLoadUnsupported` (a 32-lane subgroup, `count` 1/2/4, a `Shared` 16-bit source, a `Private` destination of `2 * count` elements of the same type). The oracle reads each supplying lane's row as ordinary logged `Shared` loads (so a missing barrier is `DataRace`) and distributes at the rendezvous; lanes that supply no row are not evaluated. `tests/kernel_matrix_load.rs` writes the expected lane distribution as plain `(row, col)` formulas from the PTX description, for every count, plain and transposed, plus the race, the unevaluated lanes and the checker's refusals. The serial C and `MatrixStore` follow in this row's next slices. Lane-table sources and the patent read: `docs/options-u8-copy-atoms.md` S2 and the private review record (U8b); the 8t-owns-tile-t address rule has no second source yet.

**Who is affected and the migration.** Every consumer that matches `Stmt` exhaustively (an emitter lowering `kernel::Stmt`: baracuda, fishstringer, openclownfish, rockfish, and any other `lower_kernel` implementation) gets a compile error for the new `MatrixLoad` arm; every consumer that matches `KernelError` exhaustively gets one for `MatrixLoadUnsupported`. To migrate, add an arm: either lower it (on sm_75+ `ldmatrix.sync.aligned.m8n8.x{count}[.trans].shared.b16`, row address of lane `8t + r` as above) or return your usual unsupported-statement decline naming `MatrixLoad`; nothing else changes, and no existing kernel contains the statement. The serial C reference (`unpopped-cpu-c`) spells it.

---

## `0.47.6` — attention backward C differential: absolute tolerance (tests only); launch grid read from scalar arguments (additive, ROADMAP U22)

Corrects the `0.47.5` entry: `kernel_attention_backward_emit_agrees.rs` compares the C against `run_launch` within 1e-4 of the largest gradient, not 3 ulps. The first CI run showed why: `dQ` element 12 is 2e-4 from terms in the hundreds and differed by 4 ulps (C rounds per operation, the oracle per statement), and a cancelling sum has no meaningful ulp bound. A test tag containing `/` also broke the temporary file path and is fixed. No kernel or oracle change.

`LaunchShape` gains `grid_dims: Option<[GridDim; 3]>` beside the static `grid`, set by `with_grid_dims`; `GridDim` is `Static(n)`, `Param(local)` (the argument is the block count) or `CeilDiv { param, by }` (the blocks that cover `param` elements `by` at a time, the usual `(n + by - 1) / by`). `LaunchShape::resolve_grid(value)` returns the grid for given argument values. **Additive**: the field is new on a `#[non_exhaustive]` struct and defaults to `None`; with it set `grid` is `[1, 1, 1]` and means nothing, so an emitter reads `grid_dims` (found by baracuda#356 G1; a consumer that ignores it sees one block, which the conformance test makes visible). The checker (`BadLaunch`) requires each extent to name an integer scalar parameter, a positive divisor, and no cluster beside a dynamic grid. The oracle resolves the grid from the scalar arguments before the run and traps `ArgMismatch` for an argument that gives no block (below 1, or past `u32`); `ExecId::GridDim` inside the kernel is the resolved value. The serial C computes `gd0..2` from the parameters, refuses a value below 1 (status 3), and refuses the dynamic grid together with a `Device` barrier, a peer access, several devices, a dynamic-extent allocation, or `GridDim` inside a callee. `tests/kernel_grid_dynamic.rs` (five tests; mutant: `CeilDiv` without the round-up is caught by two) and `unpopped-cpu-c/tests/kernel_grid_dynamic_emit_agrees.rs` (CI is the first C run; the author's host C toolchain hangs).

---

## `0.47.5` — attention backward conformance kernels A5 (ROADMAP U10; tests only)

`kernel_attention_backward.rs` and `unpopped-cpu-c/tests/kernel_attention_backward_emit_agrees.rs` pin attention backward written with the kernel layer alone, no new IR: from the forward inputs, output, upstream gradient and the saved row log-sum-exp, each thread recomputes `P = exp(S - lse)`, the row constant `delta = rowsum(dout * o)`, `dP = dout V^T` and `dS = P (dP - delta)`; one kernel owns a query row (`dQ`), one owns a key row (`dK`, `dV`), so no atomic is needed. The host reference is whole-matrix `f64`, itself checked against central finite differences of the forward loss. Oracle against the reference within 2e-3 of the largest entry; the C against `run_launch` within 3 ulps (CI is the first C run; the author's host C toolchain hangs). Seeded mutants caught by the oracle test: `delta` dropped, `lse` unused, the `dK` scale dropped, `dV` weighted by `dS` instead of `P`. ROADMAP U10 row corrected to match 0.44.17 to 0.44.21. Closes the kernel layer of U10; the plan-layer `Access::Attention` stays held on D2.

---

## `0.47.4` — docs: re-score of the IR union at 0.47.3 (coverage index 35% to 50%), dated measurement

Second measurement of the seven capability surveys (519 rows) at 78c7d38e, with per-survey evidence under `docs/ir-union-evidence/rescore-2026-11-15/`. Nothing was run; the note states what the number does not mean. No code change.

— lane: unpopped

---

## `0.47.3` — feat: `unpopped::launch_cases`, the shared cross-emitter conformance corpus for `Backend::lower_kernel`

Additive. `launch_cases()` returns launched elementwise `KernelFn`s (F32, I32, U32) with their arguments and the oracle's expected output bytes, so every emitter repo runs the same cases (ROADMAP U20 part a).

— lane: unpopped

---

## `0.47.2` — docs: ROADMAP U20 sized for the lower_kernel launch-case harness

Sizing of the launch-case conformance corpus and the Vulkan host glue; no code change.

— lane: unpopped

---

## `0.47.1` — docs: ROADMAP U36 deferred with two triggers

U36 (asymmetric im2col padding) is deferred per PM ruling; it starts when a consumer needs it or with the next breaking release. No code change.

— lane: unpopped

---

## `0.47.0` — Breaking: re-vendor KISS 0.18.0, `structure_key` schema `sk8`: each operand sub-key carries its dtype, a quantized contraction keys its block length (unpopped-vocab 0.47.0)

The vendored KISS corpus moves to 0.18.0 (`11407f7`, boards 430, 443, 444). The key changes: `STRUCTURE_KEY_VERSION` 7 to 8 (every token begins `sk8|`; an `sk7` token declines as `UnsupportedSchemaVersion { version: 7 }`); each operand sub-key ends in the operand's own dtype (`co/00/v4/d16/f/f32`, a quant form after it as `/dl` or `/dc`) and the first sub-key's dtype must equal the cell's primary dtype; a quantized contraction field ends `/q<scale dtype>/g16` or `/g32`, the weight's block length. Two cells that differed only in an operand's dtype (an `f8e8m0` and an `f16` block scale, which the corpus kept as a known residual since `sk5`) now key differently.

API: `OperandKey` gains `dtype` and `OperandKey::new` takes it; `ContractionKey` gains `block: Option<BlockLength>` and `with_block`; `OperandDesc` gains `block_len` and `with_block_shape`; `TokenDecline` gains `PrimaryDtypeMismatch`, `OperandDtypeDisagrees` and `BadBlockLength`; `DeriveDecline` gains `BlockLengthUnsupported`, `BlockLengthMissing` (a designated scale needs a weight `block_shape` whose product is 16 or 32) and `ReservedOperandDtype` (a reserved dtype at any operand now declines, not only operand 0). `from_token` refuses the same tokens `parse_token` attributes. Unpopped reads and writes no matmul op-attributes blob, so the changed blob needs no code here.

Verified: the three vendored files equal the KISS blobs; 36 positive and 38 decline vectors match byte for byte; all 75 derivation vectors match; eight seeded mutants of the new rules each fail a test (the block set, the primary-dtype rule in both decoders, the carried-dtype rule in both, the per-operand dtype, the derived block length, the canonical block spelling).

---

## `0.46.4` — the core's module groups are declared in `[architecture]` and judged by CodeRipper (ROADMAP U32)

`.coderipper.toml` now declares `unpopped` as five module groups with layers, bottom first: `core-ir`, `core-plan`, `core-lowering`, `core-oracle`, `core-lift`, so `ARC-001` and `ARC-002` judge the module graph of the core, not only the crate edges. Declaring them found one real upward dependency, fixed here: the kernel checker (`kernel_check/async_copy`) named the oracle for `elem_bits`, so `elem_bits` and `elem_size` moved from `oracle/elem.rs` into `types.rs` (the oracle re-exports them; no path or behaviour changes). The crate-level edges that name `unpopped` are `[[architecture.allow]]` entries with reasons, and the 1700 core API budget is dropped because `ARC-006` counts crate-level components only (stated in the file).

Verified: `coderipper check ARC-001` to `ARC-012` pass (`ARC-010` does not report); a seeded `ir.rs -> plan` edge fails `ARC-001` (`core-ir depends on core-plan`) and the clean tree passes.

---

## `0.46.3` — the module cycles inside `unpopped::oracle` are dissolved, no behaviour or path change (ROADMAP U35)

CodeRipper `MOD-002` reported two Info cycles inside `oracle`: `kernel_call` and `kernel_resume`, and `kernel_eval`, `kernel_mem` and `kernel_sync`. The edges ran back through four things, now moved to where they point: `KernelTrap` is the leaf module `kernel_trap` (still `oracle::kernel_eval::KernelTrap` by re-export), `Stamp` lives in `kernel_sync`, the `impl Machine` block of `kernel_mem` is the new module `kernel_mem_ops` (so `kernel_mem` holds the race rules and the memory types and no longer names the machine), and `extern_reference` moved into `kernel_resume`. Text moved verbatim; items that crossed a module boundary became `pub(super)`.

Verified: `coderipper check MOD-002 --profile extended` reports no cycle (it reported both on main); `MOD-005` lists no new file; the workspace tests are unchanged.

---

## `0.46.2` — `unpopped-cpu-c` narrow-float `Div`, transcendentals and a compound expression are now checked against the oracle (ROADMAP U34)

No emitter change: this adds the corpus U26 left open. `Div`, `Sqrt`, `Rsqrt` and `Tanh` on `F16` and `Bf16` agree with the oracle byte for byte (exhaustively measured over every finite pattern), `Bf16` `Exp`/`Log`/`Sin`/`Cos` likewise; the `F16` forms of those four differ in at most 4 of 63,488 patterns, by one narrow ulp (the C evaluates in `float` through the host libm, which is not correctly rounded; the oracle evaluates at `f64`). `tests/kernel_narrow_float_div_transc_agrees.rs` holds the exact ones exact and the four transcendentals and a two-deep expression to one narrow ulp, the oracle's tolerance band; a seeded perturbation of the encode fails the exact cases.

---

## `0.46.1` — `plan.rs` is split into twelve section modules, no behaviour or path change (ROADMAP U30, part 2)

`crates/unpopped/src/plan.rs` held about 3,060 code lines and was named by ten files (CodeRipper `MOD-005`). Its non-test code now lives in `src/plan/`: `types` (`Schedule`, `KernelPlan`, `PlanError` and the declines), `build` (`build_plan` and its entry points), `contraction`, `roles` (`rr_role` and the multi-output gate), `views` (views, gather, scatter, offsets), `dtype_float`, `dtype_int`, `dtype_misc` (the per-dtype op gates), `admissibility` (coord, typed, qualified, fma), `out_post` (`out_dtype` and reduction-post gates) and `geometry` (row reduce, scan) and `window` (window, im2col, row sort). The text of each item moved verbatim; private functions became `pub(super)`, and `plan.rs` keeps its documentation, the in-file tests, and a glob re-export of each section, so every public and crate-visible path is unchanged.

Verified: the workspace builds and the workspace tests are unchanged. Not here: the oracle-internal cycles (U35) and the module groups in `[architecture]` (U32).

---

## `0.46.0` — Breaking: re-vendor KISS 0.17.1, `structure_key` schema `sk7`, `MAX_OPERANDS` 16 (unpopped-vocab 0.46.0)

The vendored KISS corpus moves to 0.17.1 (`cc67e48`). The only key change is the schema event: `STRUCTURE_KEY_VERSION` 6 to 7 (every token now begins `sk7|`; an `sk6` token declines as `UnsupportedSchemaVersion { version: 6 }`) and `MAX_OPERANDS` 8 to 16 (Classify 6.4-0002). `StructureKey::operands` is therefore a 16-element array. A token that lists more than `MAX_OPERANDS` operands now declines as the new `TokenDecline::TooManyOperands { got }` (the enum is `#[non_exhaustive]`), where it declined as `Unrecognized` before.

Verified: the three vendored files equal the KISS blobs (`git hash-object`); the 71 derivation vectors match; the byte-match leg's pins moved (36 positive and 29 decline vectors). Nothing else in KISS 0.17.0/0.17.1 reaches the key: the window `padding_lo`/`padding_hi` split and the matmul fields live in op attributes this crate does not parse, and no key byte moves for them.

`unpopped`'s optional `convert` feature (the tree-sitter walkers `Frontend`, `lift`, `lift_elementwise`, `lift_reduction`, `lift_scan` and the `*_with` forms that take a `ResourceMap`) is now the crate `unpopped-convert`, which carries Unpopped's version number. `unpopped` no longer depends on `tree-sitter` and has no `convert` feature or `unpopped::convert` module, so the stable core no longer names its parser technology (CodeRipper `ARC-003`, `ARC-004`).

Migrating: replace `unpopped = { version = "0.46", features = ["convert"] }` with an additional `unpopped-convert = "0.46"` dependency, and `unpopped::convert::` with `unpopped_convert::`. The two crates.io dependents using the feature are `baracuda-cuda-parse` and `fishstringer-slang-parse`; both were notified. Added to the core for the split: `Lifted::inferred` (`Lifted` is `#[non_exhaustive]`), and `lift::unary_fn`, `lift::binary_fn` and `ResourceMap::{output_name, input_names, param_names}` became public.

Verified: the 37 tests of the moved files pass in the new crate (12 unit, 4 + 12 + 9 integration), the workspace builds, `cargo doc` and `cargo clippy -D warnings` are clean, and `coderipper check ARC-003` and `ARC-004` pass on the branch where main reports the two findings each.

---

## `0.45.19` — `oracle.rs` is split into ten section modules, no behaviour or path change (ROADMAP U30, part 1)

`crates/unpopped/src/oracle.rs` held 2,859 code lines and named ten other modules (CodeRipper `MOD-005`, thresholds 2,234 lines and seven modules). Its evaluators now live in `src/oracle/`: `buffers` (`TypedBuffer`), `elem` (element-type facts and raw element access), `float_codec` (the half and FP8 codecs and raw byte access), `value` (the `Val` domain and the raw-bits decoders), `scalar_ops` (independent op semantics), `expr_eval` (the `ScalarExpr` evaluator and the store), `plan_eval` (the entry point, layout math, row sort, elementwise and reduction), `plan_contract` (contraction, the fold steps and row reduce), `plan_window` (scan, window and im2col) and `fidelity` (`compare` and the fidelity a plan is entitled to). The text of each section moved verbatim; the items became `pub(super)` (and `Eval`'s fields, and the methods of `Val`) so the sections and the existing `kernel_*` modules reach each other as they did in one file. `oracle.rs` keeps its documentation, the existing `kernel_*` module list, the in-file tests, and `pub use` of every public item (`TypedBuffer`, `evaluate`, `Fidelity`, `required_fidelity`, `required_fidelity_with_exactness`, `compare_for_plan`, `compare_for_plan_with_exactness`, `compare_for_plan_within`, `compare`, and the crate-visible `elem_bits`), so no public path changes.

Verified: `coderipper check MOD-005 --profile extended` no longer lists `oracle.rs` (nor any new file) as a size or coupling outlier; it lists `plan.rs` (part 2 of U30). The `oracle` unit tests, the workspace build and the workspace tests are unchanged. Not here: the two Info-severity `MOD-002` cycles inside `oracle` (`kernel_call`/`kernel_resume`, `kernel_eval`/`kernel_mem`/`kernel_sync`, ROADMAP U35) and the 82-member `Machine` type remain.

---

## `0.45.18` — module cycles dissolved in `unpopped`, `unpopped-cpu-c` and `unpopped-vocab`; `plan::IntegerOpsGate` (ROADMAP U27, U28, U29)

CodeRipper's `MOD-002` (extended profile) found a cycle between top-level modules in each of three crates. All three are gone, with no behaviour change.

`unpopped` (U27): `plan` no longer names a backend type. `try_build_plan_for` and `build_plan_for` are generic over a one-method trait, `plan::IntegerOpsGate`, that every `Backend` implements through a blanket impl in `backend.rs`, so a concrete backend and a `&dyn Backend` are both accepted exactly as before (a source-compatible widening of the parameter; `integer_div_gate_is_opt_in` gains a test that a `&dyn Backend` decides the gate as the concrete one does). The kernel revision hash (`revision_hash_of`, FNV-1a) moves from `contract` to a leaf module `revision`, so `backend` and `contract` no longer call each other for it.

`unpopped-cpu-c` (U28): the helpers every module shares (`refuse`, `ctype`, `buffer_ptr`, `signature`, `ident`, `Emitter`, `ModuleCtx`, `LaunchInfo`) move to a leaf module `base`; `kernel`, `launch`, `dynamic`, `collective`, `module` and `mma` depend on it instead of on each other. `unpopped-vocab` (U29): `PrecisionGuarantee` moves from `plan` to `sku`, where `KernelSku` uses it, and `plan` re-exports it, so `unpopped_vocab::plan::PrecisionGuarantee` and the crate-root path are unchanged.

Verified: `coderipper check MOD-002 --profile extended` reports no cycle across top-level modules in any of the three crates (on `main` it reports the four-module cycle in `unpopped`, the three-module cycle in `unpopped-cpu-c` and the two-module cycle in `unpopped-vocab`); the workspace builds and its tests pass unchanged. Not here: two Info-severity cycles inside `unpopped::oracle` (`kernel_call`/`kernel_resume`, and `kernel_eval`/`kernel_mem`/`kernel_sync`) remain and are ROADMAP U35.

---

## `0.45.17` — the plan gate admits integer elementwise `Max`/`Min` for a backend that declares `total_integer_ops` (ROADMAP U33)

An Elementwise `Max` or `Min` at `I32`, `I64`, `U32` or `U64` is admitted by the plan gate (`check_int_op_admissibility_for`) when the backend declares `Backend::total_integer_ops`, as integer `Div`, `Rem`, `Select` and the comparisons already are. It is exact and total (the larger or smaller operand, no NaN, no overflow), the plan oracle evaluates it exactly since 0.40.10, and an emitter spells it as a compare-select (`unpopped-cpu-c` already spells it at the kernel layer). A backend that does not opt in is refused exactly as before, and a narrower integer dtype (`I8` and the like) stays refused even with the flag. Rockfish asked for this (PM notice, 2026-11-13).

Verified: `total_ints_flag_admits_int_max_min_at_32_and_64_bit_only` (the gate, both ops at the four dtypes with and without the flag, `I8` refused with it) and the `Max`/`Min` cases added to `integer_div_gate_is_opt_in` (a default backend refused by `try_build_plan`, `try_build_plan_for` and `try_generate`; an opted-in backend builds and generates). A mutant that disables the new arm fails both.

Not here: an emitter's compare-select spelling and its device check are the emitter's (Rockfish, Baracuda, Vulkane); this release only stops the gate refusing the op.

---

## `0.45.16` — `unpopped-cpu-c` accepts a kernel whose compute dtype is `F16` or `Bf16` (ROADMAP U26 fifth slice)

A `KernelFn` whose compute dtype is `F16` or `Bf16` is no longer refused by `unpopped-cpu-c`. The unary, binary, select, fused and literal seams are keyed to `float`, so the arithmetic runs in `float`; a narrow operand decodes through the codec and a narrow result is encoded once at the store, as for a narrow operand under an `F32` compute dtype. A constant has the kernel's compute dtype, so an expression of constants alone is a narrow value and is encoded when stored. Arithmetic keeps the exact constant and rounds once at the store, which is what the oracle does; a comparison rounds each constant operand to the narrow float first, because the oracle decides a comparison on the compute dtype's value of each operand (`round_to_compute`), so `x < 0.1` is false for the F16 nearest 0.1.

Verified: `kernel_narrow_float_compute_agrees` compiles the C and compares it byte for byte with the oracle for a constant add and multiply, a comparison against an exact and an inexact constant, a square, a constant alone and a sum of constants, on 6,000-odd finite patterns of each type plus the three patterns at the nearest-0.1 value. A mutant that leaves the comparison constant unrounded and a mutant that does not treat a constant as narrow each fail it. Not covered: `Div`, transcendental unary ops and a compound expression, where `float` evaluation can differ from the oracle's `f64` by a double rounding on a tie (the tolerance band `unit_roundoff` is `f32`'s).

This closes ROADMAP U26.

---

## `0.45.15` — `unpopped-cpu-c` spells an MMA with `F16`/`Bf16` operand fragments (ROADMAP U26 fourth slice)

A `Stmt::Mma` whose `A`, `B` or extra fragments are `F16` or `Bf16` (the `nvidia.mma.sync.m16n8k16` f16 and bf16 atoms, `F32` accumulator) is no longer a typed refusal in `unpopped-cpu-c`. The gather decodes each narrow fragment element through the codec into the `double` the product and the ascending-`k` sum already run on, and the accumulator is rounded once to `F32` as before. A narrow accumulator stays refused: no atom has one, so its encode could not be checked against the oracle.

Verified: `the_narrow_float_atoms_agree_with_the_oracle` compares both atoms with the oracle over a deterministic fragment fill; a mutant that gathers the raw pattern instead of decoding it fails it. The old test that expected a refusal of the f16 atom is replaced by it.

Open under U26: a narrow compute dtype.

---

## `0.45.14` — `unpopped-cpu-c` spells an atomic `Add`/`Exchange` on `F16`/`Bf16` (ROADMAP U26 third slice)

A launched `AtomicRmw` `Add` or `Exchange` on a narrow float is no longer a typed refusal in `unpopped-cpu-c`. `Add` decodes the stored pattern and the operand to `float`, adds, and encodes once, so every add rounds once to the element (ties to even) exactly as the interpreter does; `Exchange` moves the operand's bits, a NaN payload included. `Max`, `Min` and the bitwise combines on a narrow float stay refused (the checker admits none). The atomic and multicast-reduce operand now goes through `value_expr`, so a narrow operand is the pattern and not a widened `float`.

Verified: `kernel_narrow_float_atomic_agrees` compiles the C and compares a 4 x 3 launch with the interpreter for the tie case (`2048 + 1` leaves 2048), exact adds and exchanges carrying NaN payloads, on both types; a mutant that adds the raw patterns and a mutant that round-trips the exchange through the codec each fail it.

Open under U26: a narrow compute dtype and the MMA fragments. The packed `half2`/`bf16x2` atomic forms (U12b) are not spelled.

---

## `0.45.13` — `unpopped-cpu-c` computes arithmetic and comparisons on `F16`/`Bf16` (ROADMAP U26 second slice)

`unpopped-cpu-c` no longer refuses `Add`, `Sub`, `Mul`, `Div`, a comparison or another operator on a narrow float. A narrow operand (a local, a scalar parameter, a `Cast` to a narrow type) is decoded to `float` through the codec, the whole expression computes in `float` with no rounding between nodes, and a narrow result is encoded once at the store, the bind or the assignment. That is the oracle's contract (`unit_roundoff`: a narrow float computes at `f32` precision inside a tolerance band and rounds once at the store). A comparison yields 1.0 or 0.0 in its operands' dtype, as the IR says. `narrow::guard` is replaced by `narrow::moved` and `narrow::operand`, which rewrite the expression before lowering.

Verified: `kernel_narrow_float_arith_agrees` compiles the C and compares it byte for byte with the oracle for `Add`, `Sub`, `Mul` and `CmpLt` on 6,000-odd finite patterns of each type; a mutant that skips the decode and a mutant that skips the encode each fail it. The old refusal test is removed because the refusal is gone.

Still refused or open under U26: a narrow compute dtype, the narrow atomic combine (`launch.rs::atomic_new`) and the MMA fragments (`mma.rs::fragment_ctype`). `Div` and the transcendental ops are computed in `float` and rounded once, so they can differ from the oracle's `f64` evaluation by a double rounding on a tie; the new test does not cover them.

---

## `0.45.12` — docs: review records

Documentation only; no code change.

## `0.45.11` — refactor, `ExternSig` moves to `kernel_extern`; ROADMAP rows U27-U30 for the coderipper ARC/MOD findings

First step of the architecture programme (CireSnave 2026-11-12: "start fixing the issues they find"). coderipper 0.43.59 (`MOD-002`, `MOD-005`, `MOD-008`, `ARC-011`, `--profile extended`, at 4b0bd4a9) reports six findings above Info for this workspace; one is fixed here and four are scheduled as rows. The `crate::kernel_check` <-> `crate::kernel_uniform` cycle came from one type: `ExternSig` (what an `ExternCall` is checked against) lived in `kernel_check`, which calls `kernel_uniform`, which needed the type back. It now lives in `kernel_extern`, next to the declarations it describes; `kernel_check`, `kernel_uniform` and `kernel_module` import it from there, and the cycle is gone (the same check at the new head lists the other five cycles, so it still finds them). No behaviour or public API changed: `ExternSig` is `pub(crate)`.

Rows U27 (`backend`/`contract`/`pattern`/`plan` cycle), U28 (`unpopped-cpu-c` `dynamic`/`kernel`/`launch`/`narrow`/`typed`, which U14 and U16 introduced), U29 (`unpopped-vocab` `plan`/`sku`) and U30 (the `oracle.rs` and `plan.rs` size and coupling outliers) record each finding's edges and a size. The 23 Info findings and the `[architecture]` declaration follow in their own PRs.

**Tests:** none added (a move of a `pub(crate)` type); `cargo test --workspace` unchanged.

Second step of the architecture programme (CireSnave 2026-11-12: "start fixing the issues they find"; PM task arc-mod-programme). The repository had no `[architecture]` table, so coderipper's ARC rules reported "not run" for it. `.coderipper.toml` now declares the four crates as components and four layers, bottom first: `vocabulary` (`unpopped-vocab`, policy, stable), `core` (`unpopped`, policy, stable), `emitters` (`unpopped-cpu-c`, adapter, volatile) and `verification` (`unpopped-conformance`, test support); an edge may point to its own layer or one below. `ratchet = true` records that waivers may only fall (there are none). With coderipper 0.43.59 at this head: ARC-001 judges 5 crate edges and finds none against the layers, ARC-002 finds no cycle, ARC-005 (depend toward stability) reports 0, ARC-004 reads 1339 public signature sites.

Declaring `[architecture.volatile]` (the optional `tree_sitter` frontend and its `convert` feature) surfaced one real finding, now ROADMAP row U31: the stable core's public `convert::Frontend` names `tree_sitter::Tree` (ARC-003 low x1, ARC-004 medium x2); fixing it is a breaking move of the `convert` feature, scheduled and not done here. Row U32 schedules the module groups of `unpopped` for after the MOD-002 cycles (U27) and the `oracle.rs`/`plan.rs` split (U30), because a group declared today would start as violations. Once a repository declares a table, the portfolio workflow fails any ARC rule that reports "not run", so the declaration also carries what ARC-006, ARC-007 and ARC-012 read: public-API budgets (`core` 1700, `vocab` 1100, `emitters` 8, measured at 1572, 1028 and 2 public items with about 8% headroom; a PR that grows past one raises it on purpose), `vocab` owning the vendored KISS `dtype_manifest` data (no other component names it), and the conformance suite as the composition root (it alone builds an emitter). The portfolio workflow was pinned to coderipper 0.9.14 (`portfolio.yml@d14a22b6`), whose configuration schema has no `architecture` table, so the declaration made that job fail with `unknown field architecture`; `.github/workflows/verify.yml` now pins `portfolio.yml@33cc3b7e` (coderipper 0.43.49, the newest the workflow file installs). All findings are advisory: the same sweep already exits 3 on main with 83 findings (dependency-freshness, lint-suppression and the MOD rows), and the portfolio check in CI stays green.

**Tests:** none (configuration and docs); each ARC check was run against the committed head and the sweep run with and without the file as a control (83 findings without, 86 with: the three above).

---

## `0.45.10` — fix, the oracle rounds an `f64` to `F16`/`Bf16` once; `unpopped-cpu-c` spells a wide-source `Cast` to them (ROADMAP U26, first slice)

The oracle encoded an `f64` compute value to `F16` or `Bf16` by rounding to `f32` first (`f as f32`), so a value a hair above a tie of the 16-bit format landed on the tie in `f32` and then went to even: `1 + 2^-11 + 1e-12` gave `0x3C00` where the correctly rounded result is `0x3C01`. `encode_float` now narrows through an `f32` rounded to odd (`f64_to_f32_odd`), which makes the second rounding exact; every `F16`/`Bf16` result the oracle produces from an `f64` (a store, a `Cast`, the 16-bit atomic `Add`) is rounded once. Results differ only for inputs within an `f32` ulp of a 16-bit tie.

`unpopped_cpu_c::CpuC::lower_kernel` now spells a `Cast` from `F64`, `I32`, `U32`, `I64` or `U64` to `F16`/`Bf16` (it used to decline, since a `float` detour rounds twice) through two `double` encoders, `unp_d_to_f16` and `unp_d_to_bf16`, emitted only when a body calls them; a NaN keeps its sign. A directed rounding mode and `ClampFinite` still decline. Narrow arithmetic and a narrow compute dtype are still refused (the rest of U26).

**Tests:** `kernel_narrow_float_wide_cast_agrees` (3: an `F64` a hair either side of every 11th tie for both formats, the 32/64-bit integer sources, the encoder's presence), `an_f64_rounds_once_to_a_16_bit_float` (oracle); 6 seeded mutants of the C encoder and its spelling caught (tie rounding, both overflow guards, a `float` detour, a NaN's sign; the two overflow-edge `>=`/`>` mutants are equivalent: the carry already gives infinity).

---

## `0.45.9` — refactor, `ExternSig` moves to `kernel_extern`; ROADMAP rows U27-U30 for the coderipper ARC/MOD findings

First step of the architecture programme (CireSnave 2026-11-12: "start fixing the issues they find"). coderipper 0.43.59 (`MOD-002`, `MOD-005`, `MOD-008`, `ARC-011`, `--profile extended`, at 4b0bd4a9) reports six findings above Info for this workspace; one is fixed here and four are scheduled as rows. The `crate::kernel_check` <-> `crate::kernel_uniform` cycle came from one type: `ExternSig` (what an `ExternCall` is checked against) lived in `kernel_check`, which calls `kernel_uniform`, which needed the type back. It now lives in `kernel_extern`, next to the declarations it describes; `kernel_check`, `kernel_uniform` and `kernel_module` import it from there, and the cycle is gone (the same check at the new head lists the other five cycles, so it still finds them). No behaviour or public API changed: `ExternSig` is `pub(crate)`.

Rows U27 (`backend`/`contract`/`pattern`/`plan` cycle), U28 (`unpopped-cpu-c` `dynamic`/`kernel`/`launch`/`narrow`/`typed`, which U14 and U16 introduced), U29 (`unpopped-vocab` `plan`/`sku`) and U30 (the `oracle.rs` and `plan.rs` size and coupling outliers) record each finding's edges and a size. The 23 Info findings and the `[architecture]` declaration follow in their own PRs.

**Tests:** none added (a move of a `pub(crate)` type); `cargo test --workspace` unchanged.

---

## `0.45.8` — docs: review records

Documentation only; no code change.

## `0.45.7` — fix, an `F16` NaN keeps its sign in the oracle, and `unpopped-cpu-c` decodes it that way (ROADMAP U25)

The oracle's binary16 decode (`f16_to_f64`) returned a NaN of unspecified sign for every NaN pattern, so an `F16` NaN lost its sign bit the moment it was read (`0xFE00` re-encoded as `Bf16` gave a positive NaN) while `F32` and `Bf16` NaNs kept theirs. One rule now covers all three, the one hardware follows: a narrow float NaN keeps its sign bit through a decode and every re-encode (the payload is still canonicalised: the binary16 codec writes `0x7E00`). `unpopped-cpu-c` drops its positive-NaN `F16` decode wrapper (`unp_f16_dec`) and calls the codec's `unpopped_f16_load` directly, which already carries the sign. Only a NaN's sign bit of an `F16` value changes; no finite value, no infinity and no `Bf16`/`F32` result does.

**Tests:** `a_narrow_to_narrow_cast_agrees` (`kernel_narrow_float_emit_agrees`, 16-bit outputs compare byte for byte, NaN sign included) fails against the C with the oracle fix reverted (checked) and passes with it; `a_narrow_float_nan_keeps_its_sign` (oracle).

---

## `0.45.6` — feature, a 16-bit float `AtomicRmw` `Add`/`Exchange` and `multimem.red` `Add` on `F16`/`Bf16` (ROADMAP U12b)

The oracle's atomic combine (`atomic_apply`) now handles `F16` and `Bf16`: `Add` is the exact sum of the old and new values rounded once to the element (nearest, ties to even, so `2048 + 1` stays `2048` in `F16`); `Exchange` moves the bits unchanged. The checker admits an `AtomicRmw` `Add`/`Exchange` on a global or `Shared` `F16`/`Bf16` element (`Max`, `Min` and the bitwise ops stay refused) and a `Place::Multicast` `AtomicRmw` `Add` on them (`multicast_red_ok`, `multimem.red.add.f16`/`bf16`). The float order of a `multimem.red` stays unspecified inside a band. `unpopped-cpu-c` still refuses a narrow atomic combine with a typed error (its C operators would act on the pattern: ROADMAP U26); the packed `half2`/`bf16x2` forms are not added. No public API changed.

**Tests:** `kernel_atomic_half` (3: twelve tie-rounded adds, exact adds and an exchange keeping a NaN payload, Max/Min/And refused), `kernel_multicast` (the 3-device all-reduce on `F16`/`Bf16`, exact and tie-rounded).

---

## `0.45.5` — feature, `unpopped-cpu-c` spells a dynamic-extent `Shared` or `Private` allocation (ROADMAP U16)

`unpopped_cpu_c::CpuC::lower_kernel` now lowers a kernel with an `Extent::Param` allocation (CUDA's `extern __shared__`, sized by a scalar launch argument), which it used to refuse. C cannot size an automatic array at run time (MSVC has no VLAs), so the kernel becomes two functions: a body `<name>_impl` that takes each dynamic array as a pointer parameter (`sh<i>_dyn`), and the entry point, which reads the scalar, returns status 2 for a count that is not positive, `calloc`s one zeroed copy per block of the grid (status 3 if that fails), calls the body and frees the arrays whatever it returns, so every bounds check inside the body is still a plain `return 1`. `#include <stdlib.h>` is emitted only for such a kernel; every other kernel's C is unchanged. An index past the count is status 1, as the interpreter's `AllocOutOfBounds`; a cluster peer (`Place::ClusterPeer`) reads a dynamic array. Still typed refusals: a dynamic extent in a launch of several devices and in a callee of a module (each a ROADMAP U16 remainder). No public API changed.

**Tests:** `kernel_dynamic_shared_emit_agrees` (7: counts 4 and 9, a `Private` array, a cluster exchange, an index past the count, a non-positive count, the emitted text), 2 seeded mutants of the emitted C caught.

---

## `0.45.4` — feature, `unpopped-cpu-c` spells `F16` and `Bf16` in a kernel (ROADMAP U14); the oracle converts a float to an integer

`unpopped_cpu_c::CpuC::lower_kernel` now lowers a kernel with `F16` or `Bf16` buffers, parameters, locals and shared allocations. A narrow float is its 16-bit pattern in C (an `unsigned short`) and moves unchanged through `Load`, `Store`, `Select`, `MaskedLoad`/`MaskedStore`, `CopyAsync` and `Place::Multicast` (`multimem.st`); a `Cast` to or from it uses the `cfamily::half_helpers` codec (decode to `float`, encode once to nearest even, overflow to infinity); `multimem.ld_reduce` on a narrow element decodes every device's copy, combines in `float` (`Add`, `Min`, `Max`) and encodes once, as the oracle does. What stays refused, with a typed error that says to `Cast` to `F32` first: arithmetic or a comparison on a narrow value, a narrow compute dtype, a `Cast` from `F64`, `I32`, `U32`, `I64` or `U64` to a narrow float (it would round twice), `Saturation::ClampFinite` and a directed rounding mode into a narrow float (ROADMAP U26). No public API changed.

**Oracle fix (found by the differential):** a `Cast` of a float to an integer in a kernel trapped with "integer expression outside the v0 subset" although the checker admitted it; the oracle's integer evaluator read the operand as an integer. A float-to-integer `Cast` now goes through the float node (rounded by the mode, saturated into the destination, NaN to 0).

**Tests:** `kernel_narrow_float_emit_agrees` (11: a decode of all 65536 patterns of each type, an encode on and between the patterns and at the overflow edge, narrow-to-narrow and 16-bit-integer sources, a float-to-integer cast, bit moves with NaN payloads, a launched copy through shared memory, the refusals, 4 seeded mutants of the emitted codec), `kernel_multicast_emit_agrees` (narrow `multimem.st` and `ld_reduce`, 2 more mutants) and `kernel_cast_float_to_int` (2); 6 of 6 seeded mutants of the source caught. The multicast fixture computes a narrow element in `f32` (it does no arithmetic on it).

---

## `0.45.3` — fix, the C reference's test harness: `-ffp-contract=off` and correctly typed 8/16-bit buffers

`crates/unpopped-cpu-c/tests/support/cc.rs` now passes `-ffp-contract=off` to GCC and Clang. The emitted C promises one rounding per operation; a compiler that fuses `a * b + c` into a fused multiply-add rounds once, a ulp away, and the CI runner's compiler began doing so: a rerun of main's own commit failed `kernel_emit_agrees::f32_arithmetic_rounds_every_operation_like_float` and `elementwise_binary_with_constants_agrees_f32_and_f64` on `verify`, `msrv` and `all-features`, where the same commit had passed hours earlier. Test harness only; no crate source changed.

The harness's C driver also declared every buffer of an integer narrower than 32 bits as `int*` (and sized it by four bytes); the runner's newer GCC treats the mismatch with the kernel's `const signed char*` parameters as an error (`-Wincompatible-pointer-types`), so the sparse and block-scaled MMA suites (`mma_chain_sp_*`) failed to compile. `kernel_run.rs` now declares `I8`/`U8`/`I16`/`U16` buffers with their own C types and widths.

---

## `0.45.2` — docs, ROADMAP rows U13-U24 for the IR gaps found by the paged-decode coverage check; U9c and U12b updated

Every gap the FlashInfer paged-decode coverage check and baracuda#356 found is now a ROADMAP row with an owner and a size (CireSnave's full-union standard: "refused" is a gap). New rows: U13 `CopyAsync` predicated/zero-fill/cache-hint/pipeline, U14 cpu-c `F16`/`Bf16`, U15 8/16-lane packed values, U16 cpu-c dynamic `Shared`, U17 PDL `griddepcontrol`, U18 `Stmt::For` unroll hint (0.46.0, BREAKING), U19 C-family frontend (XL), U20 `lower_kernel` for the CUDA and Slang emitters, U21 texture/surface, U22 expression-valued grid, U23 struct parameters, U24 the `multimem` refusals. U9c records that its trigger (pointer values) is met; U12b widens to a plain `AtomicRmw` on 16-bit floats. Docs only; no code changed.

---

## `0.45.1` — feature, `GeneratedKernel::interface`, a `KernelInterface` for a lowered kernel (PM ruling 2026-11-11 on fishstringer#17)

`Backend::lower_kernel` now has somewhere to say how its result is launched. **`GeneratedKernel::with_interface(KernelInterface)` and `GeneratedKernel::interface() -> Option<&KernelInterface>`** (new module `unpopped::kernel_interface`). **Additive:** `GeneratedKernel` is `#[non_exhaustive]`, the new field is `None` by default, and `KernelInterface` and every type in it are `#[non_exhaustive]` with constructors and `with_*` builders. The interface is **not** part of `revision_hash` (the emitter-set fields follow from the source the emitter wrote).

The **core-derived half**, `KernelInterface::of(&KernelFn)`, is the same for every emitter: `launch` (the `LaunchShape`: block, grid, subgroup range, cluster, devices, or `None`), `params` (the `Param` list in declaration order) and `dynamic_shared` (each `Shared` allocation whose extent is a scalar parameter, `Extent::Param`: allocation index, name, element, and the index of the parameter that sizes it; a `Private` or static allocation is not listed, and an extent naming no scalar parameter is left out rather than guessed). The **emitter-set half**, empty by default and set through builders, is what only the emitter knows: `bindings` (parameter, space, slot), `params_block` (fields with name, offset and type, size, alignment, whether it is passed by address as a CUDA `__grid_constant__`), `entry_symbol` (a linkage name different from `GeneratedKernel::name`), `buffer_guarantees` (alignment, `restrict`), `launch_bounds` and `max_regs`, `cooperative`, `requires` (capability names a consumer declines on before it builds a pipeline), `compiler_args`, `spec_constants` (a value left as a specialization constant: a block axis or a dynamic extent) and `fidelity_notes` (where the emitted kernel differs from the kernel's semantics in a way the source does not show). The field list is the union of what Fishstringer's Slang, Vulkane's SPIR-V and HLSL and Baracuda's CUDA launchers asked for; a grid derived from scalar parameters and struct-typed scalar parameters are not in it because the IR has neither yet (ROADMAP rows follow). **`unpopped-cpu-c`:** `lower_kernel` sets the core-derived half; its C function takes each buffer as a pointer, shape, strides and base, a calling convention, so it sets no emitter-set field.

**Tests:** `kernel_interface` (6: the derived half read from a kernel with two dynamic `Shared` allocations, a static one and a `Private` one; the empty interface; an orphan extent left out; the emitter-set half empty by default; each builder; the revision hash unchanged) and `kernel_interface_emit` (cpu-c's `lower_kernel` carries the derived interface). 10 of 10 seeded mutants caught.

---

## `0.45.0` — **BREAKING**: `Stmt::MulticastLoadReduce`, a read that reduces across the devices of a launch (ROADMAP U12 slice 4)

**New `Stmt` variant: `Stmt::MulticastLoadReduce { local, place, op, order }`** (PTX `multimem.ld_reduce`). It declares `local` as the reduction by `op` over every device's copy of the element a `Place::Multicast` names. `Stmt` is exhaustive on purpose, so **a consumer that matches `Stmt` without a wildcard must add an arm**; a grep of the `origin/main` of baracuda, vulkane, fishstringer, fuel and KISS found no such match (no `Stmt::` match arm, and only two files name `Stmt` at all, both constructing variants), but those repos pin `unpopped` 0.43.2, so none has been built against this version. This is the one break of ROADMAP U12, so the second number moves.

`op` and the element: `Add`, `Min` or `Max` on `I32`/`U32` (exact; `Add` wraps) and on `F16`/`Bf16`, whose sum is accumulated in `f32` and rounded to the element once; `Add` on `F32` (one rounded add per device; the order across devices is unspecified in a band, as a float atomic's, and the oracle adds in device order). A NaN operand of a 16-bit `Min`/`Max` is unspecified. `order` is `Relaxed` or `Acquire`; the access is at `System` scope. The place must be a `Place::Multicast`, in a launch of several devices, on a buffer the kernel can read. `check_kernel` refuses anything else with `KernelError::MulticastUnsupported` (or `PeerUnsupported` in a launch of one device). The second all-reduce form is an `ld_reduce` on one device followed by a multicast `Store`.

**Oracle:** each device's copy is read as an atomic access, so the read races only with a plain write, and an `Acquire` takes in what a `System`-scope release published; the local is divergent in the uniformity analysis. **`unpopped-cpu-c`:** a loop over the devices folding in order (integer and `F32` elements; a 16-bit float element is not spelled by this emitter at all, so those are the oracle's alone). **Tests:** `kernel_multicast_load_reduce` (12: the three ops on integers, `F32` inside a band, 16-bit sums that differ between one `f32` accumulation and per-step rounding, 16-bit `Min`/`Max`, the second all-reduce form, an `ld_reduce` after a multicast `Store` needing a `System` barrier, an `Acquire` that orders a hand-off and a `Relaxed` read that races, atomics not racing with it, and the checker's refusals) and `kernel_multicast_emit_agrees` (the C against the oracle on 12 kernels, 8 mutants of the emitted C). 13 of 13 seeded oracle, checker and uniformity mutants caught.

---

## `0.44.41` — docs, ROADMAP E16 and the integer semantics note record that Vulkane opted in to the total integer ops

`vulkane-spirv-emit` now returns `Backend::total_integer_ops() = true` (vulkane#152): guarded `Div`, `Rem`, `Select`, comparison and `ConstInt`, with 288 device results matching the host rule. This was reported by the PM; this lane did not re-run it. `ROADMAP.md` row E16 and `docs/int-div-shift-semantics.md` ("Opted in so far") say so; Baracuda and openclownfish are still to opt in. No code changes.

---

## `0.44.40` — feature, `Place::Multicast`, a store and a reduction into one element on every device (ROADMAP U12 slice 3)

`Place::Multicast { buffer, coords }` names one element of a buffer **on every device of a multi-device launch at once** (PTX `multimem`). A `Store` on it writes the value to every device's copy (`multimem.st`; `I32`, `U32`, `F32`, `F16`, `Bf16`). An `AtomicRmw` on it combines the value into every device's copy (`multimem.red`): it must have `scope: System`, `order: Release` (the hardware always releases at system scope) and no `old` value, and its op and element are `Add`, `Min` or `Max` on `I32`/`U32`, or `Add` on `F32`. A `Load`, `AtomicCas` and `MaskedStore` on a multicast place, and a multicast place in a launch of one device, are refused: `KernelError::MulticastUnsupported` (new) and `PeerUnsupported`. A `Load` that reduces across devices (`multimem.ld_reduce`) is slice 4. **A 16-bit float `red` (`F16`/`Bf16` `Add`) is refused for now**: it is a real instruction, but the oracle's atomic form has no 16-bit float step yet. **Additive:** `Place` and `KernelError` are `#[non_exhaustive]` and `Stmt` is untouched, so no external match breaks.

**Oracle:** every device's copy of the element is one access for the race detector (a write for the store, an atomic for the red), so a read of a multicast result is ordered only by a `System` barrier or a `System`-scope release/acquire pair, and is a `DataRace` after a `Device` or `Cluster` barrier. Float `Add` order across devices is unspecified in a band, as a float atomic's. **`unpopped-cpu-c`:** a multicast `Store` or `AtomicRmw` is a loop over the devices of the launch, each iteration a lookup in the table of that device's buffers. **Tests:** `kernel_multicast` (10: an integer all-reduce by `red.add` exact, `Min` and `Max`, an `F32` `Add` inside a band, a broadcast by `multimem.st`, the races, an out-of-range coordinate, and the checker's refusals) and `kernel_multicast_emit_agrees` (the C against the oracle on six kernels, and 4 mutants of the emitted C). 14 of 14 seeded oracle and checker mutants caught (the all-device loop, the race records, the stored result, and each checker refusal).

---

## `0.44.39` — feature, a launch that spans several devices with peer buffers (ROADMAP U12 slice 2)

`LaunchShape::devices` (default 1; `with_devices(n)`) makes a launch span `n` devices. Every device runs the whole grid on its own copy of each buffer; `ExecId::DeviceRank` and `ExecId::DeviceCount` tell them apart. `Place::Peer { buffer, device, coords }` names the copy of `buffer` that device `device` holds (the running device's own rank names its own copy); `Load`, `Store`, `AtomicRmw` and `AtomicCas` take it, `CopyAsync` does not. `Scope::System` orders across devices: a `System` barrier, atomic or fence. `check_kernel` refuses a peer place or a `System` scope in a launch of one device (`KernelError::PeerUnsupported`, `BadBarrierScope`) and a launch of zero devices (`BadLaunch`). A value read from a peer and `DeviceRank` are divergent in the uniformity analysis; `DeviceCount` is uniform; a `System` barrier makes `BlockIdx` divergent as a `Device` barrier does. **Additive:** `Scope`, `ExecId`, `Place`, `KernelError`, `KernelTrap` and `LaunchShape` are `#[non_exhaustive]`; `Stmt` is untouched, so no external match breaks. New trap: `KernelTrap::DeviceRankOutOfRange`.

**Oracle:** `oracle::kernel_launch::run_launch_devices(k, &mut [Vec<KernelArg>])` takes one argument vector per device and runs every device's grid under one schedule (devices in order, each device's blocks in order). An access across devices is ordered only by a `System` barrier or a `System`-scope release/acquire pair, and is a `DataRace` otherwise; a `Device` barrier or atomic orders one device only. Because one block runs to its end before the next, a block that waits on a flag a later device sets is a `CrossBlockWait`, so a cross-device handoff must run in device order (a chain), and an all-to-all needs a `System` barrier. **`unpopped-cpu-c`:** the C function takes every device's buffers and spells a launch of several devices as one pass over all devices' blocks per phase, a `System` barrier cutting phases as `Device` and `Cluster` barriers do; a `Place::Peer` is a lookup in a table of the devices' buffers (a harness, not NVLink); a scalar parameter in such a launch is refused. **Tests:** `kernel_device_peer` (12: rank and count, an all-gather ordered by a `System` barrier and racing without it or behind a `Device` or `Cluster` barrier, a chain reduction by `System` release/acquire and its four racing variants, per-device `Device` barriers, peer reads, rank traps, argument-shape refusals, the checker's refusals and divergence) and `kernel_device_peer_emit_agrees` (the C against the oracle on six kernels, and 4 mutants of the emitted C). 22 of 23 seeded oracle and checker mutants caught; the survivor (the per-device `Device` epoch read from device 0 always) is equivalent: a checked kernel's barriers are uniform, so every device releases them together and the epochs move in step.

---

## `0.44.38` — feature, `Place::ClusterPeer`, another block's `Shared` memory within a cluster (ROADMAP U12 slice 1)

`Place::ClusterPeer { alloc, block, index }` names element `index` of the `Shared` array `alloc` of the block of the running block's cluster with rank `block` (`x` fastest, as `%cluster_ctarank`; the rank of the running block names its own array). `Load`, `Store`, `AtomicRmw` and `AtomicCas` take it; `CopyAsync` does not. The launch must name cluster dimensions and the allocation must be `Shared`: `check_kernel` gives `KernelError::ClusterPeerUnsupported` otherwise. A value read from a peer is divergent in the uniformity analysis. **Additive:** `Place`, `KernelError` and `KernelTrap` are `#[non_exhaustive]`, so no external match breaks (`Stmt` is untouched; the five-repo grep is not needed for this slice); the new trap is `KernelTrap::ClusterRankOutOfRange`.

**Oracle:** each block's memory now lives beside its threads, and a running thread reaches the other blocks' `Shared` arrays and access logs, so a peer access is ordered by a `Cluster` barrier or by a cluster-scope release/acquire pair and is a `DataRace` otherwise. **`unpopped-cpu-c`:** a kernel that reaches a peer keeps every block resident (as with a `Device` barrier) and spells the access as `sh<i>_all[peer * len + index]`; a rank or index out of range returns status 1. **Tests:** `kernel_cluster_peer` (11: an exchange after a barrier, rank selection and the own rank, ranks outside the cluster, a peer write with and without the second barrier, peer atomics, release/acquire through a global flag and through the peer's own `Shared` flag, `x`-fastest ranks in a 2 by 2 cluster, the checker's refusals, divergence) and `kernel_cluster_peer_emit_agrees` (the C against the oracle on every fixture, and 4 mutants of the emitted address). 14 of 15 seeded oracle and checker mutants caught; the one that survives (dropping the `rank < 0` test in `peer_block`) is equivalent, because `u32::try_from` rejects a negative rank on the next line. Also corrects the doc comments on `AtomicRmw` and `Fence`, which still said a `Cluster` scope is refused (it has been admitted in a launch with cluster dimensions since 0.42.18).

---

## `0.44.37` — docs, the Slang sizing docs and corpus harness moved to fishstringer

`docs/slang-corpus-sizing.md`, `docs/slang-naming-convention-note.md`, `docs/slang-second-blocker-sizing.md` and `crates/unpopped/examples/slang_corpus_report.rs` (with its `[[example]]` entry) are deleted: fishstringer#13 (main 255f66f) holds them verbatim with a provenance header, the harness as `fishstringer-slang-parse/examples/slang_corpus_report.rs`. `ROADMAP.md` E12 and a `convert.rs` comment now point there; the other mentions (`docs/groupshared-sizing.md`, `docs/ir-union-design.md`, the Slang survey, CHANGELOG) are dated history and keep the old file names. `docs/ir-union-surveys/slang.md` and `docs/ir-union-evidence/slang-wave*.md` stay (IR-union evidence). No behaviour change.

---

## `0.44.36` — docs, options note for peer and multicast scopes and multimem ops (ROADMAP U12)

`docs/options-u12-peer-multicast.md`: what the seven languages have for cluster-peer shared memory, peer device buffers and `multimem` (evidence in the wave-2c files, ThunderKittens `multimem.cuh` read for the dtype and order table), what Unpopped lacks at 8ad1f43 (one address space per launch, no device rank, `Scope` ends at `Device`, no pointer values), three options (A places plus one `Stmt`, B statements for every form, C defer) and a recommendation: A in four slices (cluster-peer places, devices and peer buffers, multicast stores and reductions, then the one breaking `MulticastLoadReduce`). Four rulings are asked of the PM. Docs only; no code.

---

## `0.44.35` — docs, the master capability list's Unpopped column refreshed for the R5.7 rows (F3, D4, C4, C4b, F7)

`docs/ir-union-master-capabilities.md`: the Unpopped column is re-read at `origin/main` 5c12a76b now that R5.7 PRs #319 to #326 have merged. D4 (a combine function and a tuple state: `ReduceWith`/`ScanWith`, `CallTuple`, `CollectiveTuple`) and C4 (`MaskedLoad`/`MaskedStore` with a user fill) go 🟡 to ✅. F3 (Int32 accumulators landed; TF32, 3xTF32 and fp8 fast-accumulate absent), C4b (clamp and reflect are an index remap, not a named mode) and F7 (the convolution family is kernels, no fused conv op) stay 🟡, and their per-row notes say what landed and what is still missing. G3 and G4 are unchanged. No code change; the other seven columns are untouched.

---

## `0.44.34` — feature, a tuple state for a combining collective: KernelFn::results, Stmt::CallTuple and Stmt::CollectiveTuple, ROADMAP R5.7 D4b

Triton's `tl.reduce` and `tl.associative_scan` fold a tuple with a user combine (argmax carries `(value, index)`, Welford `(mean, m2, count)`), which a scalar combine (`ReduceWith`/`ScanWith`, 0.44.28) cannot express. Option B of `docs/options-d4b-tuple-state-combine.md` (PM-approved 2026-11-09): the state is `k` scalars, each its own type.

**New `Stmt` variants (`Stmt` stays exhaustive, as ruled): `Stmt::CallTuple { callee, args, results }` and `Stmt::CollectiveTuple { kind, values, results, scope }`.** Also `KernelFn::results: Vec<u32>` (the values after `result`; `KernelFn` is `#[non_exhaustive]`, so a new defaulted field breaks no literal), `KernelFn::with_results` and `KernelFn::all_results`.

- `CallTuple` calls a module function that returns several values and receives all of them, one local each, in order (`result` then `results`); `Stmt::Call` still receives the first value only. The checker types each result local against its value, the oracle and the resumable evaluator carry every value across the frame, and `unpopped-cpu-c` emits a callee with one out-pointer per value (`res`, `res1`, ...), the first byte-identical to before.
- `CollectiveTuple` takes `kind: ReduceWith | ScanWith { combine }`, `values` (one per component) and `results` (one local per component). The combine is a module function of `2k` scalar parameters (the component types, then again) that returns `k` values and reaches no barrier; the checker holds it to that, refuses an empty tuple, a mismatch of values and results, any other kind, a scope other than Subgroup or Block, and a combine that is not `(a0.., b0..) -> (r0..)` over the component types. The author asserts associativity, the oracle folds left to right in lane order, a float component is compared within a tolerance, there is no exclusive scan (as for the scalar form). It is a barrier site: uniformity marks every result divergent and refuses it under thread-dependent control.
- `unpopped-cpu-c` emits it as a block-level construct between two thread loops (`cv<n>_<k>` per component, the running state `acc<n>_<k>`, the combine called with both states and one `&cr<n>_<k>` per component).

Tests: `kernel_call_tuple` (the argmax step called in a serial loop and in a launch, hand-worked), `kernel_collective_tuple` (Triton's argmax over `(value, index)` and Chan's Welford merge over `(mean, m2, count)`, reduce and scan, block and subgroup, hand-worked values; the checker's refusals; a non-commutative combine that fixes the argument order; the call-graph cycle through a tuple collective; the divergence rule), and their `unpopped-cpu-c` twins `kernel_call_tuple_emit_agrees` and `kernel_collective_tuple_emit_agrees` (byte for byte; Welford within 2 ulps because the C evaluates a float chain in its own way). Seeded mutants all caught: 7 of the call and 16 of the collective (oracle and checker) and 3 and 6 of the emitted C.

External break surface, measured 2026-11-09 at `origin/main` of baracuda `316bb006`, vulkane `73ff8c0`, fishstringer `53fe72d`, fuel `de12d8efc` and KISS `2727c22`: no `match` over `unpopped::kernel::Stmt` outside this repo. baracuda's `extern_ptx.rs` constructs `Stmt::{Let, Load, Store, ExternCall}` and vulkane's and fishstringer's `lower_kernel_default_is_the_typed_decline.rs` call `Stmt::barrier`, which a new variant leaves alone (the same grep finds 49 files here, so the pattern works).

---

## `0.44.33` — docs-only, correct the meaning of the FireLine seam in the interface plan (definitions shared, no runtime hop required)

`docs/fireline-unpopped-interface-plan.md` section 8 heading said Fuel talks to Unpopped "via FireLine, no direct wiring". CireSnave's decision 395 (2026-11-09) says every seam has its definitions in FireLine and crates use them; nothing has to hop through FireLine at run time. Heading corrected; the content (which definitions cross) is unchanged.

---

## `0.44.32` — docs-only, options note for a tuple state in a combining collective (R5.7 D4 slice b)

Adds `docs/options-d4b-tuple-state-combine.md`: why the tuple state cannot be a packed local today (the kernel evaluator refuses a packed value; a callee has one result), three representations, and a recommendation (a struct of scalars: multi-result callees and a `CollectiveTuple` statement). No code.

---

## `0.44.31` — tests, the implicit-GEMM convolution family (forward, data gradient, filter gradient) with stride, dilation and padding at the kernel layer, ROADMAP R5.7 F7

`kernel_conv_family` (oracle, against a host scatter reference) and `kernel_conv_family_emit_agrees` (`unpopped-cpu-c` against the oracle): an NHWC convolution with stride (3, 1), dilation (2, 3), padding (1, 1), a non-square image and filter and taps off the image at both ends of both axes, as three kernel-layer kernels with the im2col index math in the loops and no staged matrix: `fprop`, `dgrad` (each input element gathers the taps that reach it, with the divisibility and range test of a strided convolution) and `wgrad`. No IR change: U9 K7 was the stride-1, dilation-1 forward kernel; this generalises it and adds the two backward convolutions CUTLASS names beside it.

---

## `0.44.30` — feature, Stmt::MaskedLoad and Stmt::MaskedStore (predicated access with a user fill value), ROADMAP R5.7 C4

`kernel::Stmt::{MaskedLoad { local, place, mask, fill }, MaskedStore { place, value, mask }}` (`Stmt` is `#[non_exhaustive]`): a load declares its local as the element where `mask != 0` and as `fill` (any value of the element type, not only zero) where the mask is zero; a store writes only where the mask holds. Where a mask is false the memory is not touched: no bounds check and no race record, so an index outside the buffer under a false mask is legal and a false lane cannot race a true one. The checker types the fill and the mask; the uniformity analysis treats a value as divergent when its mask or fill is; the oracle and `unpopped-cpu-c` run it (the C is a bounds-checked access inside `if ((mask) != 0)`).

`kernel_padding_modes` (oracle, hand-worked rows) and `kernel_padding_modes_emit_agrees` (`unpopped-cpu-c` against the oracle): a 1-D window read at positions -2..7 of a five-element array in each padding mode. Zero, NaN, constant and -inf fill are a `Stmt::MaskedLoad`; replicate (clamp) and reflect are an index remap (Min, Max) in front of a load. No IR change: no language in the survey has reflect or replicate as a built-in load mode, so the modes are expressible and this is the evidence.

---

## `0.44.29` — feature, a collective folded with a user combine function (CollectiveKind::ReduceWith and ScanWith), ROADMAP R5.7 D4

`kernel::CollectiveKind::{ReduceWith { combine }, ScanWith { combine }}` (the enum is `#[non_exhaustive]`): every lane of a `Subgroup` or `Block` receives the fold (or the inclusive prefix fold) of the scope's values under a plain module function `(a: T, b: T) -> T` with no barrier, left to right in lane order. The author asserts the function is associative, so a device may reassociate it. `check_module` resolves the function (the collective is a call edge, so a cycle is refused) and `check_kernel` alone refuses it; the oracle runs it; `unpopped-cpu-c` spells a call per lane. Not built: an exclusive scan (no identity) and a tuple (packed) state.

---

## `0.44.28` — feature, AccumSpec::Int32 and Int32Sat (s8/u8 into an s32 accumulator) for a contraction, ROADMAP U7 S1b integer part

`ir::AccumSpec::{Int32, Int32Sat { k_step }}` (`AccumSpec` is `#[non_exhaustive]`): `I8`/`U8` operands, exact products, an `i32` accumulator that wraps (`Int32`, the exact sum modulo 2^32) or clamps into the `i32` range after every `k_step` elements (`Int32Sat`, PTX `.satfinite`). The oracle models both; the plan gate admits them only for an `I8`/`U8` cell with an `I32` accumulator and output in the key, `out_dtype = Some(I32)` and the identity epilogue, else the new `ContractionDecline::IntegerPolicyMismatch { detail }`. No `StructureKey` change (the key already carries `wdt`/`acc`/`out`). The kernel lift declines them as it does every policy but `WideFloat`. `Fp8FastAccum` is not built (no documented hardware model).

---

## `0.44.27` — feature, RoundMode::NearestAway (ties away from zero) for Cast; arithmetic qualifiers refuse it

`ir::RoundMode::NearestAway` (PTX `.rna`, C `round`): a `Cast` rounds to nearest with ties away from zero, in the oracle for every inexact conversion (float to integer, f64 to f32, integer to f32/f64, 16-bit floats, MX elements). `unpopped-cpu-c` spells it for float to integer (`round`) and declines the other inexact conversions with a reason. A `Qualified` arithmetic operation takes only the four IEEE directions, so `NearestAway` there is a new `TypeError::IllegalQualifier` and a plan-gate decline. Stochastic rounding is still not here. The enum is `#[non_exhaustive]`.

---

## `0.44.26` — feature, canonical text and parser for Layout, Swizzle and ComposedLayout (swz(B,M,S)(shape:stride)) for KISS Contract 6.5 output_layouts

`unpopped-vocab`: `Display` for `Swizzle` (`swz(B,M,S)`) and `ComposedLayout` (`swz(B,M,S)(shape:stride)`), and `FromStr` for `Layout`, `Swizzle` and `ComposedLayout`. One canonical spelling: no spaces, no leading `+` or zero, no `-0`, only the swizzle shift may be negative; nesting is bounded by `MAX_DEPTH` before recursion. New `LayoutError::Parse(reason)` (the enum is `#[non_exhaustive]`). Round trip tested against the two entries of KISS `output_layout_vectors`.

---

## `0.44.25` — docs, doc comments that said Call, AtomicCas and the module type were unchecked, and the U11 note that said nothing was built

`kernel.rs` said `check_kernel` refuses `AtomicCas` and that nothing checks or runs `Stmt::Call` or `Module`; both are checked and run. `docs/options-u11-extern-and-inline-asm.md` said "nothing built" after typed `Extern` and `Stmt::ExternCall` landed (0.43.0). Comments only.

---

## `0.44.24` — fix, a flaky cpu-c row-sort test (two tests wrote the same C file name in parallel)

`kernel_emit_row_sort_agrees`: `degenerate_rows_agree` and `full_sorts_agree_in_every_form` built the same tag (`sort_F32_Asc_Both_0_2`, `..Desc..`), so the parallel tests overwrote each other's `.c` and `.exe`. The tag now includes the shape. Test-only.

---

## `0.44.23` — docs-only, the plan for moving the IR and lowering contract into FireLine interface crates

Adds `docs/fireline-unpopped-interface-plan.md`: what moves, what stays, what breaks on the first release, and the drift test. No code or version change.

---

## `0.44.22` — master capability list, every cell checked against primary sources (docs only)

`docs/ir-union-master-capabilities.md` promotes the 46-row capability grid into the master list of everything the seven kernel languages (CUDA, CUTLASS, CuTe, Slang, Mojo, Triton, ThunderKittens) can do, against the Unpopped IR at b3e44429. Every cell cites its primary source (version, path or URL, quote) in `docs/ir-union-evidence/`; the unknown count is 0. New rows C4b (padding fill modes), F9 (MMA operand count and kinds) and I1 (normalisation family, several axes). The R5.7 rows come first, each language column names the version it was read at, and a schedule-only marker flags rows KISS does not describe. The Unpopped column is refreshed (A2, A3, B1, C1, D6, E3, E4, E6, H1 had landed). KISS owns the verdict column, keyed by these row ids.

---

## `0.44.21` — tensor-core attention conformance kernel A6 (ROADMAP U10; tests only)

`kernel_attention_mma.rs` and `unpopped-cpu-c/tests/kernel_attention_mma_emit_agrees.rs` pin attention with both GEMMs on `Stmt::Mma`, written with the kernel layer alone: `S = scale * Q K^T` as two MMAs over two key tiles, a scalar row softmax between block barriers (the lanes exchange `S` and `P` through global scratch, with the atom's own fragment layout supplied as id tables), and `O = P V` as a third MMA, on an `F32` toy `m4n4k8` atom (the shipped half-precision atoms have no C element type in cpu-c). Scores pass 89 and the row maximum falls in both key tiles. Oracle against a host loop; C against `run_launch` within 2 ulps. See `docs/options-u10-attention.md`.

---

## `0.44.20` — paged-KV decode attention conformance kernel A4 (ROADMAP U10; tests only)

`kernel_attention_paged.rs` and `unpopped-cpu-c/tests/kernel_attention_paged_emit_agrees.rs` pin flash-style decode attention over a paged KV cache written with the kernel layer alone: K and V in a pool of pages, an `I32` block table in a buffer (options note Q5, no pointers) mapping (sequence, logical page) to a pool page, and per-sequence lengths (a partial last page, exactly one page, an odd count, and a zero-length sequence that yields zeros). Unused table entries name a poison page, so a wrong page, slot or length changes the answer. Oracle against a host gather; C against `run_launch` within 2 ulps. See `docs/options-u10-attention.md`.

---

## `0.44.19` — masked attention conformance kernel A3 (ROADMAP U10; tests only)

`kernel_attention_masked.rs` and `unpopped-cpu-c/tests/kernel_attention_masked_emit_agrees.rs` pin A2's online-softmax attention with a per-key visibility test (`j + lag <= row`; `lag = 0` is causal), an optional ALiBi bias `slope * (row - j)` on visible scores, and the defined result for a row that sees no key: zeros, not NaN (options note Q4). Oracle against a host loop in the same `f32` order; C against `run_launch` within 2 ulps. See `docs/options-u10-attention.md`.

---

## `0.44.18` — flash-style attention conformance kernel A2 (ROADMAP U10; tests only)

`kernel_attention_flash.rs` and `unpopped-cpu-c/tests/kernel_attention_flash_emit_agrees.rs` pin an online-softmax attention written with the kernel layer alone: no score matrix, per row and output column a running max, sum and accumulator, rescaled by `exp(m - m')` when a key raises the max. The oracle result matches A1's naive kernel and the host loop; the C matches `run_launch` within 2 ulps. See `docs/options-u10-attention.md`.

---

## `0.44.17` — naive attention conformance kernel A1 (ROADMAP U10; tests only)

`kernel_attention_naive.rs` and `unpopped-cpu-c/tests/kernel_attention_naive_emit_agrees.rs` pin a single-head attention written with the kernel layer alone (scores into a scratch buffer, row max, `exp(s - max)` sum, weighted values; `F32`, one thread per query row, scores past 89 so an `exp` without the max subtraction overflows). Oracle against a host loop; C compiled and run against `run_launch` within 2 ulps. Nine seeded mutants are caught by the oracle test (the overflow ones depend on the oracle rounding `F32` locals, the fix in the same queue); one is equivalent and documented. See `docs/options-u10-attention.md`.

---

## `0.44.16` — the kernel oracle rounds a floating local to its own type

`Let`, `Assign` and a call's scalar argument now round a floating value to the local's type (`F32`, `F16`, `BF16`, `F32Strict`) when it is written, as the serial C does for a `float` variable; before, the oracle kept the `f64` result in an `F32` local between statements, so `exp(234)` stayed finite and `2^24 + 1 - 2^24` was `1` where `float` C gives `inf` and `0`. Found writing the U10 attention kernel A1. `tests/kernel_f32_local_rounding.rs` is red on the old behaviour (an overflowing local, an assigned local, an `F64` control); the full `unpopped`, `unpopped-cpu-c` and `unpopped-vocab` suites pass unchanged, so no test moved and no tolerance was touched. Recorded in `docs/ir-kernel-layer.md` section 5.

---

## `0.44.15` — docs: options note for U10 attention at the kernel layer; ROADMAP U9b marked done

`docs/options-u10-attention.md` proposes scope A for ROADMAP U10 (kernel-layer attention conformance kernels A1 to A4 and A6 with cpu-c differentials and seeded-mutation passes, no new IR; backward held) and lists the plan-layer items that stay blocked on KISS and Fuel. The U9b row is updated to match #305 and #306. No code changes.

---

## `0.44.14` — cpu-c spells `I4`/`U4` kernel buffers and sub-byte `Cast` (ROADMAP U9b S2; additive: a refusal becomes an acceptance)

A kernel `Load` of an `I4`/`U4` buffer element is spelled as a shift and mask of the packed byte (low nibble first; `I4` sign-extended by xor-and-subtract), a widening `Cast` as the plain C conversion and a narrowing `Cast` as a wrap modulo 16. The buffer argument is `const unsigned char*`. `kernel_subbyte_load_refused.rs` becomes `kernel_subbyte_emit_agrees.rs` (C compiled and run against `run_launch` over all 16 nibble values and the narrowing wrap); five seeded mutants caught. S3 adds the dequantizing GEMM conformance kernel (`out[r][c] = sum_k (w4[r][k] - zero[g]) * scale[g] * x[k][c]`, `I4` and `U4` weights; `kernel_dequant_gemm.rs`, `kernel_dequant_gemm_emit_agrees.rs`; five seeded mutants caught: nibble order, zero point ignored, scale group ignored, zero group ignored, k stride).

---

## `0.44.13` — sub-byte `Cast` endpoints `I4`/`U4` (ROADMAP U9b S1; additive: a refusal becomes an acceptance)

Ruled by the PM 2026-11-05 (`docs/options-u9b-subbyte-dequant.md`). `check_cast` now accepts `I4` and `U4` against an integer endpoint with `Saturation::Wrap`
(widening is exact: `I4` sign-extends, `U4` zero-extends; narrowing wraps modulo 16); `types::{is_subbyte_int, subbyte_range}` are new. The oracle evaluates
a sub-byte value as a local, a constant or a narrowing `Cast`. The checker refuses, typed, a `Store` of a sub-byte element (sub-byte buffers are read-only in
kernels in v1: a store is a read-modify-write of a byte two threads share) and any operator over a sub-byte operand (widen it with a `Cast` first); a
saturating cast or one against a float endpoint is still refused. `int_range` is unchanged (47 call sites treat it as "an arithmetic integer"). The C emitter
still does not spell an `I4` buffer (slice S2, pinned by `kernel_subbyte_load_refused.rs`). Tests: `kernel_subbyte_load` (6); nine seeded mutants caught.

---

## `0.44.12` — CUDA Tile IR reader spike (a report and a throwaway probe; docs and tools only)

`docs/cuda-tile-ir-reader-spike.md` and `tools/spikes/cuda_tile_probe.py`: NVIDIA/cuda-tile read at `0192668`, parse and validate only,
no lowering. 105 ops, 29 bytecode files (25 parsed, 4 of 4 structural rejections matched), 96 of 105 ops used by the 92 text tests;
the suite is not a lowering oracle and the open dialect has no `mbarrier`/`wgmma`/`cp.async` ops. Nothing copied from the repository.

---

## `0.44.11` — GEMM-family kernel K6: a K loop of `Stmt::Mma` accumulating in the fragment (ROADMAP U9; tests only)

`unpopped-cpu-c/tests/kernel_gemm_mma_chain_emit_agrees.rs`: two `Stmt::Mma` run back to back over two K slices, the second reading
the first result as its `C` (`d` is `c`), for a dense atom, a 2:4 sparse atom, a block-scaled atom and both (the toy 4-lane
atom of the extras tests). For each the compiled C agrees with the launch interpreter byte for byte, and the interpreter chained
result equals the sum of the two slices run as separate single-slice MMAs on a zero `C`, which pins the accumulation itself.
Four seeded product mutants (the oracle ignoring `C` in the integer and in the float path, the C emitter starting its
accumulator at zero, its K loop one short) are all caught. The sparse WGMMA/tcgen05 atoms and a real warp-level tile loop
wait for a second lane-table source (ROADMAP U7 / U8b).

---

## `0.44.10` — GEMM-family kernel K7: implicit-GEMM convolution forward (ROADMAP U9; tests only)

`conv_implicit_gemm` (`tests/support/conv.rs`, copied into cpu-c): NHWC forward convolution as a GEMM over `(r, s, c)` with the
im2col index math inside the loop and zero padding by skipping taps outside the image, no staged matrix. The shapes make an
index mix-up loud: a non-square image (4x5), a non-square filter (3x2), padding on height only, three input channels, two
output channels, two batches (one block each). Oracle, the C compiled with a host compiler, and a direct host convolution
agree. Twelve seeded mutants (pad dropped or added, filter or input coordinates swapped, batch ignored, bounds swapped
or off by one, channel loop short, output coordinates swapped, accumulator not accumulated) are all caught. dgrad, wgrad
and grouped convolution follow only if a consumer asks.

---

## `0.44.9` — GEMM-family kernel K5: grouped GEMM by a problem table (ROADMAP U9; tests only)

`grouped_gemm` (`tests/support/grouped.rs`, copied into cpu-c): three GEMMs of different shapes `(3,2,4)`, `(4,4,2)`, `(2,4,3)`
in one launch, one block per problem, a `U32` problem table `[P, 6]` of `m, n, k` and element offsets into one flat buffer per
operand (the kernel-layer form of a grouped / pointer-array GEMM until pointer values exist, ROADMAP U9c); a thread outside
its problem's `m x n` does nothing, and `d` is exactly the packed outputs so a stray write runs off or overwrites a neighbour.
Oracle, the C compiled with a host compiler, and the host loop agree. Eleven seeded mutants (block index unused, bounds
swapped or removed, `k` end wrong, each of the three offsets ignored, row strides swapped, accumulator not accumulated) are
all caught.

---

## `0.44.8` — GEMM-family kernel K4: split-K with a `Device`-barrier fix-up (ROADMAP U9; tests only)

`split_k_with_fixup`, the stream-K shape without atomics: the two blocks of a `1x1x2` grid write half-K partials to a
global workspace, a `Device` barrier orders the phases, and block 0 adds them into `out`. Oracle, the C (the S6a phase
loop) and the host loop agree. Five seeded mutants (barrier removed or demoted to `Block`, colliding workspace slots, one
partial read, slice not chosen by block) are caught; moving the fix-up to block 1 survives and is equivalent (either block
computes the same `out`).

---

## `0.44.7` — GEMM-family kernel K3: split-K in a block and across blocks (ROADMAP U9; tests only)

`split_k_in_block` (two thread layers per output sum their half of K, publish through `Shared`, a `Block` barrier, one adds
the two) and `split_k_across_blocks` (a `1x1x2` grid, each block adds its half into `out` with a device-scope
`AtomicRmw Add`), both equal to the unsplit product on mixed-sign data; oracle, C compiled with a host compiler, and host
loop agree. Nine seeded mutants (slice end short, slice start wrong, barrier removed, one partial only, wrong slot, atomic
add to max or exchange, block index unused) are all caught.

---

## `0.44.6` — re-vendor KISS `dtype_manifest.json` (KISS#772; vendored data and its pin only)

`crates/unpopped-vocab/kiss/dtype_manifest.json` re-vendored verbatim from KISS `e786097`: only the `generated_from` member
changed (it names the emitting tool now); no entry, count or schema moved. Blob `129690fe` read back equal to KISS, 0 CR bytes;
the content pin in `tests/kiss_byte_match.rs` (length 3,650, FNV-1a-64) and the `kiss/README.md` table moved with it.

---

## `0.44.5` — CHANGELOG fragments and `tools/stamp-version.py` (the version-stamp pilot; tools and docs only)

`changelog.d/<topic>.md` fragments and `python tools/stamp-version.py <version>`, ported from coderipper's pilot to
Unpopped's layout: a PR adds a fragment and never edits `CHANGELOG.md`, a `Cargo.toml` version, `Cargo.lock` or the cpu-c
README pins; the one command sets the version in the root path-dependency lines, the four crates, the four `unpopped*`
lockfile entries and the README pins, writes one `## `<version>` — <kind>` heading from the fragments above the newest entry,
and deletes them. Self-tested on a throwaway fragment (`--dry-run`, then a real run, `cargo check --workspace --locked`
green, CRLF kept, a repeat of the same version refused). This PR carries only its fragment and no number: the gate stamps it.

---

## `0.44.4` — GEMM-family kernel K2: aux outputs, `dbias` and `amax` by atomics (ROADMAP U9; tests only, stacked on 0.44.3)

`aux_outputs` in `tests/support/gemm.rs`: the same main loop, then `D = acc`, a mask `acc > 0`, the per-column sum of
`relu(acc)` by `AtomicRmw Add` (`dbias`) and the maximum of `acc` by `AtomicRmw Max` (`amax`, started at `i32::MIN`), on
a mixed-sign dataset and an all-negative one (on the second, `max(relu(acc))` would be 0, not the maximum, which a
positive-only dataset cannot tell apart). Oracle, the C compiled with a host compiler, and the host loop agree. Eight
seeded mutants (add to max, max to min, no relu in `dbias`, mask flipped or inverted, `dbias` by row, `D` clamped,
`amax` of the clamped value) are all caught; the last survived the first, positive-only dataset.

---

## `0.44.3` — GEMM-family kernel K1: the fused-epilogue integer GEMM (ROADMAP U9; tests only)

`tests/kernel_gemm_family.rs` and `unpopped-cpu-c/tests/kernel_gemm_family_emit_agrees.rs` (builder `tests/support/gemm.rs`,
copied into cpu-c): `out = relu(2 * (A.B) + 3 * C + bias[col])`, one thread per output on a 4x4 launch, `I32` so a plain
host loop is the exact reference, with data that clamps some outputs and not others. The oracle, the C compiled with a
host compiler, and the host loop agree. Twelve seeded mutants (alpha, beta, C, bias dropped; bias indexed by row; relu
dropped or flipped; K loop short; A or B transposed; output transposed; accumulator not accumulated) are all caught.

---

## `0.44.2` — options note for U9 (the GEMM family at the kernel layer); docs only

`docs/options-u9-gemm-family.md` (ROADMAP U9, issue #120): scope A approved by the PM 2026-11-04 (kernel-layer conformance
kernels K1..K7, no new IR, one PR each), what each U9 item becomes, and the plan-layer items that stay blocked on Fuel, KISS
and the PM (D2, P9). `StructureKey` is not touched.

---

## `0.44.1` — the double-buffered `cp.async` conformance kernel (ROADMAP U8 S4; tests only, stacked on 0.44.0)

`tests/kernel_pipeline_double_buffer.rs` and `unpopped-cpu-c/tests/kernel_pipeline_emit_agrees.rs` (the builder is
`tests/support/pipeline.rs`, with a copy in cpu-c): four threads sum a four-tile pipeline through a two-stage `Shared`
ring, prefetching tile `k + 1` while consuming tile `k` of the mirror thread, one group committed per iteration. The
correct kernel sums to `[436, 432, 428, 424]` and the C agrees byte for byte; waiting for too little, dropping the read
barrier and dropping the reuse barrier are each a typed trap (`UninitializedShared`, `UninitializedShared`,
`DataRace`). Writing the third found that the 0.44.0 oracle logged the destination write only at the wait, so a refill
issued before another thread's read passed silently; 0.44.0 now logs the issue as a write too.

---

## `0.44.0` — **BREAKING**: `Stmt::{CopyAsync, AsyncCommit, AsyncWait}`, `cp.async` in the IR (ROADMAP U8 S1)

`Stmt` is exhaustive, so three new variants break every downstream `match`; `KernelError` gains `AsyncUnsupported` and
`KernelTrap` gains `AsyncRace { alloc }` and `AsyncUnwaited` (both `#[non_exhaustive]`). `CopyAsync { dst, src, elems }`
copies 4, 8 or 16 bytes from a readable global buffer place to a `Shared` allocation place; `AsyncCommit` closes the
thread's open copies into a group (an empty commit still makes one, as on hardware); `AsyncWait { pending }` lands the
older groups. `check_kernel` refuses a destination that is not a `Shared` allocation, a source that is not a global
buffer, a write-only source, mismatched element types and other sizes. The oracle reads the source at issue and writes
the destination at the wait; touching a destination element before it lands is `AsyncRace`, a copy never waited for is
`AsyncUnwaited`, the issue and the landing are both logged `Shared` writes (the hardware may write any time after issue, so
a refill races a reader unless a barrier follows the read; another thread reads a landed copy after a barrier).
`unpopped-cpu-c` performs the copy at issue and spells commit and wait as nothing. Not checked statically: the
destination's alignment to its size, and whether a wait covers a copy (both depend on run-time values and control
flow; the oracle traps on the second). Tests: `kernel_async_copy` (14), `kernel_async_copy_emit_agrees` (4, real host C
compiler); 15 seeded oracle/checker mutants and 3 emitter mutants all caught.

---

## `0.43.3` — cpu-c tests no longer reach outside their crate (sweep SUP-004; tests only)

`kernel_emit_argmax_agrees.rs` took `arg_loop.rs` from `../../unpopped/tests/support`, a path the published `unpopped-cpu-c`
package does not contain. The helper is now a copy in `unpopped-cpu-c/tests/support/` (header says to change both).

---

## `0.43.2` — options note for U8 (copy atoms, pipelines and roles); docs only, stacked on 0.43.1

`docs/options-u8-copy-atoms.md` (ROADMAP U8, issue #119): what exists, the line between IR and idiom, four slices
(S1 `cp.async` and async groups recommended first; S2 `ldmatrix`/`stmatrix` held on a second lane-table source; S3
`mbarrier`/TMA/descriptors waits for the Baracuda sm_90 emitter; S4 pipelines and roles as recipes, no IR node) and six
questions for the PM. Nothing is built.

---

## `0.43.1` — the oracle and cpu-c run an `ExternCall` through its reference (additive, ROADMAP U11 step 2; stacked on 0.43.0)

The oracle runs `Stmt::ExternCall` as a call of the declaration's `reference` kernel on the calling thread, in both evaluators (`run_module`, and `run_launch_module` with a frame stack per thread); a declaration with no reference traps `Unsupported("an Extern with no reference body")`. `unpopped-cpu-c` spells it as a C call of the reference (the reference is emitted with the other callees); a declaration with no reference, or with a body of its own target `"cpu-c"` which it would have to honour, is refused with a typed `UnsupportedKernel` rather than silently replaced. Only a device leg can show an asm body means what its reference means (step 3). A declared `sync` effect is not modelled by the reference run: the oracle rendezvouses only if the reference itself holds a barrier. Tests: `kernel_extern_run` (6) and `kernel_extern_emit_agrees` (6, byte-for-byte against the oracle on a host C compiler); four oracle and five emitter seeded mutants all red.

## `0.43.0` — typed `Extern` declarations and `Stmt::ExternCall`, checked (**breaking**: `Stmt` gains a variant; ROADMAP U11 step 1; version proposed, the PM allocates)

`Module` gains `externs: Vec<ExternDecl>` (`#[serde(default)]`, so older modules load) and `Stmt::ExternCall { decl, args, results }`. An `ExternDecl` has scalar `params` and `results`, declared `Effects` (`pure`, `sync`, `volatile`; `reads`/`writes` reserved and empty in v1 because there are no pointer operands), a `TargetBody` per target (`BodyText::Asm` with `{N}` operand placeholders, or `BodyText::Symbol`) and an optional `reference` kernel. `check_module` holds a declaration to its own words (`pure` excludes volatile, sync and memory effects, and needs a result; no `Thread` sync; one body per target; placeholders within the operands; a reference is a plain scalar kernel with exactly the declared signature and no extern call) and a call to its declaration (arity, argument and result types, result locals declared by the call, a sync scope the launch has). The uniformity rule treats a `sync` call as a barrier site (also through `Call`) and marks the results of a call that is not pure, or has a divergent argument, as divergent. `check_kernel` alone refuses an `ExternCall`. **The oracle and cpu-c do not run it yet** (typed `Unsupported` / refusal): running the `reference` is step 2. Tests: `kernel_extern_check` (10 tests); nineteen seeded mutants (one per check) all red.

## `0.42.31` — options note for U11, typed `Extern` and inline asm (docs only)

`docs/options-u11-extern-and-inline-asm.md`: the shape of a typed `ExternDecl` (declared effects, per-target bodies, an optional reference kernel) and `Stmt::ExternCall`, approved by the PM as written (Q1-Q6). Nothing is built; no behaviour changes.

## `0.42.30` — cpu-c spells `Stmt::Mma` extra operands (additive, ROADMAP U7 S3b; version proposed, the PM allocates)

`unpopped-cpu-c` now spells an atom with 2:4 metadata and/or block scales instead of refusing it: the extras get id tables from the atom like A, B and C; a sparse `A` is expanded into a dense matrix through the metadata (the two other positions of a group are zero); scales multiply the factors as `(a * sa) * (b * sb)` per `k` block, in the oracle's order. Preconditions the C cannot check (the oracle traps on them): broadcast lanes agree, a metadata nibble is `i0 < i1`. A statement whose `extra` list is not the atom's is refused with a typed error. Tests: `kernel_mma_extras_emit_agrees` compiles and runs the C against `run_launch` byte for byte for a sparse s8 atom, a scaled f32 atom, both together and a broadcast scale. Eight seeded mutants (kept positions swapped, compressed slot swapped, scale block index, `SFB` stride, sparse `A` ignored, metadata mask, `SFA`/`SFB` swapped, `SFB` stride +1) all red.

## `0.42.29` — 2:4 sparse and block-scaled MMA atoms (additive in behaviour; `Stmt::Mma` gains a field, ROADMAP U7 S3)

An `MmaAtom` may now carry **extra operands**, numbered after C: `with_sparse_24(a, (meta_dtype, meta_layout))` stores `A` compressed as `M x K/2` and adds an `M x K/4` metadata operand (the low four bits of an entry are `i0 | i1 << 2`, the kept positions in a group of four `k`, `i0 < i1`); `with_block_scale(block, dtype, (sfa, sfb))` adds the scales `SFA` (`M x K/block`) and `SFB` (`K/block x N`), applied as `(a * sa) * (b * sb)` per `k` in `f64` (float accumulators only). The flags compose. An extra operand's layout need only **cover** its matrix, since scales are broadcast on hardware; lanes that hold one element must hand over the same bits (else the oracle traps). `Stmt::Mma` gains `extra: Vec<u32>` (the `Private` fragments of the extra operands, in `MmaAtom::extras()` order; `#[serde(default)]`), which the checker holds to the atom's operand list, types and lengths; `MmaAtom::values` and `dims` are no longer `const`. New `MmaAtomError::{NotACover, BadFlag, FlagTwice}`. **No PTX `mma.sp` or block-scaled constructor ships**: their metadata and scale-factor lane tables are not checked against anything but their author, so the flags are exercised by a toy 4-lane atom in `kernel_mma_flags`; `unpopped-cpu-c` refuses an atom with extra operands with a typed error (next slice). Tests: expected D is a plain triple loop over the dense matrices (sparse `A` expanded by the host, scales applied per element), with controls (compressed `A` read as dense differs; unit scales differ); metadata with `i0 > i1` and `i0 == i1` trap; a broadcast scale agrees or traps; refusals of every bad flag. Six seeded mutants (kept positions swapped, `SFB` dropped, scale block index wrong, equal positions accepted, broadcast disagreement ignored, sparse `A` dims left at `K`) all red.

## `0.42.28` — cpu-c spells `Stmt::Mma` (additive, ROADMAP U7 S2)

`unpopped-cpu-c` now emits a `Stmt::Mma` as a block-level construct between two thread loops: per subgroup of the atom's lane count it gathers the lanes' `Private` A, B and C fragments into the logical matrices through id tables baked from the atom (`MmaAtom::id`), forms `D = A.B + C` (floats from `C` in ascending `k` in `double`, rounded once when stored; integers exact in `long long`), and scatters D back. The shipped f16 and bf16 atoms are refused with a typed error naming the dtype (this emitter has no half C type); the s8 atom and a toy `F32`-operand atom with the PTX layouts (atoms are data) are spelled. Tests: `kernel_mma_emit_agrees` compiles and runs the C and compares it byte for byte with `run_launch`, including a case where the f32 sum is inexact; four seeded mutants (C dropped, accumulator `float`, D scattered to one subgroup's lanes, B read transposed) all red. **Builds on #283 (0.42.27).**

## `0.42.27` — `Stmt::Mma`: a warp-level matrix multiply-accumulate in the IR, checker and oracle (additive, ROADMAP U7 S2)

`Stmt::Mma { atom, a, b, c, d }` is a rendezvous of one subgroup (like `Collective`): each lane hands over its A, B and C fragments (`Private` arrays) and receives its share of `D = A.B + C`. **The checker** requires a launch whose subgroup size is exactly the atom's lane count, fragments that are `Private`, static, of the atom's element type and `values` long, and uniform control (`BarrierDivergent` otherwise); new `KernelError::MmaUnsupported`. **The oracle** gathers the lanes' fragments into the logical matrices through the atom's layouts, sums the exact products and `C` in `f64` in ascending `k` order and rounds once to the accumulator type (integers: exact, wrapping), and scatters `D` back; an unstored fragment slot traps `UninitializedPrivate`. A device may sum in another order, so compare floats within a tolerance. `unpopped-cpu-c` treats it as a barrier site and **refuses to spell it yet** (next slice). Tests: `kernel_mma` runs the f16, bf16 and s8 atoms with fragments placed by the PTX tables written independently, against a plain triple loop; refusals and the trap each have a control. Seeded mutants (B indexed transposed, C dropped, D scattered to the wrong lane) all red; dropping the integer `wrap` is an equivalent mutant (the store truncates to the same bits). **Stacked on #282 (0.42.26).**

## `0.42.26` — `unpopped::mma::MmaAtom`, MMA atoms as data (additive, ROADMAP U7 S2 first step)

A new `MmaAtom` type: the logical `M x N x K`, the A/B/accumulator types, the lane count and the thread-value `Layout` of A, B and C/D (column-major logical matrices; index `lane + lanes*value`). `MmaAtom::new` refuses a layout that is not a bijection onto its matrix, a scope other than `Subgroup`, and a wrong size. Shipped atoms: PTX `mma.sync` `m16n8k16` f16 and bf16 into f32, and `m16n8k32` s8 into s32; the `m16n8k8` tf32 atom waits for a tf32 operand notion (no tf32 `ElementKind`). No `Stmt` yet: `Stmt::Mma` (checker, oracle, cpu-c) follows. Tests: `mma_atoms` checks every fragment element against the PTX fragment tables written independently as `(row, col)` formulas; three seeded stride mutants all red. The tables and the layouts were both written from the same PTX ISA text, so they agree on a shared reading; an hardware or CUTLASS-derived cross-check is still open.

## `0.42.25` — cpu-c spells `Private` arrays (additive, ROADMAP U7 S2 groundwork)

The serialized thread-loop C now accepts a `Private` allocation: one slice of `n` elements per thread of the block (thread `t`'s element `o` is `t*n + o`, bounds-checked against `n`), also across `Device` barriers. It was refused before ("only Shared is spelled"). A `Private` array passed to a callee is still refused (its slice is not the callee's whole array); `Constant` and dynamic extents are still refused. `Stmt::Mma` fragments (U7 S2) need this. Tests: `kernel_private_array_emit_agrees` (C vs the launch oracle, per-thread-distinct data, with and without a Device barrier; two seeded mutants, a shared slice and a one-thread stride, both red).

## `0.42.24` — a full `[M,N]` C operand on a contraction (additive, ROADMAP U7 S1a-2)

**An Unpopped extension, not KISS** (KISS pins no C operand). A contraction's extra input `Input(2..)` that is a dense row-major `[M,N]` buffer is read at the output element `[m,n]`, so `D = alpha*(A.B) + beta*C` is an ordinary epilogue; a rank-1 extra input stays the `[N]` per-column bias. `StructureKey` already tells the two apart through `OperandKey::bcast` (bias broadcast over M), so no key change and no KISS RFC (PM ruling, 2026-11-03; `crates/unpopped-vocab/tests/a_full_c_and_a_bias_have_different_keys.rs` is the proof). Changed: the legacy key bridge admits a dense `[M,N]` extra operand (a strided, column-major, row-broadcast, wrong-shape or rank-3 one still declines); `oracle::eval_contraction` reads by operand rank and refuses a wrong-shape C by name; `kernel_lift::ContractionExtra::{Bias, FullC}` and `lift_contraction_opdef_with` (the default stays `Bias`). The role-driven `derive_structure_key` does not inspect an extra operand, as before. **Epilogue only** (PM ruling D2): C is added after the K-sum in the wide type, also under an `AccumSpec` policy; C as the initial accumulator, and its `u*|C|` bound, belong to `Stmt::Mma` (S2). Evidence per row, not a device run: an independent reference, the compiled-C differential (f32, f64, dense and column-major C), and 11 seeded mutants, all caught (one survivor, a rank-3 extra, was found and given its test).

## `0.42.23` — reduced-precision accumulation policies for a contraction (additive, ROADMAP U7 S1a; an Unpopped extension, not KISS)

`AccumSpec` gains four precision policies, each with a `k_step` (the atom's K): `Tf32` (inputs rounded to TF32, ties away from zero), `Tf32x3` and `Bf16x3` (head and remainder split, product `hh + hl + lh`, the `ll` term dropped) with an `f32` accumulator, and `F16Accum` (an `f16` accumulator, nearest even, overflow beyond 65520). The oracle's model: converted inputs, exact products, a sum in `f64` inside each step of `k_step` elements, the accumulator rounded after every step, so the bytes are deterministic (`oracle/accum_policy.rs`). `OpDef::with_accum` selects one; the operator stays a sum over `K` (the in-crate guard `accumspec_is_a_precision_policy_and_never_an_operator_choice` gets its arms). **Gate:** a policy needs `F32` operands (TF32 family) or `F16` (`F16Accum`) and `k_step >= 1`, else `ContractionDecline::AccumPolicyMismatch`. **Lift:** `lift_contraction_opdef` declines every policy but `WideFloat`, typed, so `unpopped-cpu-c` has no policy reference yet. **The declared bound per emitter** (a policy may be claimed only with a stated bound: `(gamma_K + gamma_s + d(P)) * sum|a~ b~|`, zero for a bit-exact reproduction) is in `docs/accum-policies.md`, with the mapping to KISS's two-valued `MathFidelity`. **Not here (S1b, with the mixed-dtype `StructureKey` change the PM deferred):** `Int32`/`Int32Sat` and `Fp8FastAccum`, which need an output dtype different from the inputs. **Tests:** `tests/contraction_accum_policy.rs` (7) holds the oracle to a reference written independently (TF32 by `f64::round`, bf16 and f16 through the `half` codec) over a corpus built so each policy departs from the plain sum and `k_step` matters, plus the plan and lift declines; three unit tests check the oracle's TF32 and its own f64-to-f16 rounding against exact integer arithmetic and `half`'s `from_f32`. Fifteen seeded mutants caught (TF32 truncating, keeping 11 bits; the `x3` forms dropping or adding a term; the accumulator never rounded or rounded to the wrong type; `k_step` ignored; the f16 overflow threshold, subnormal quantum and tie rule; the gate and the lift decline removed). **Finding:** `half::f16::from_f64` (2.7.1) mis-rounds values near a tie (already filed upstream as VoidStarKat/half-rs#151; 55 per million inputs with default features, 456 without); the oracle rounds exactly and says why.

## `0.42.22` — options note for U7, MMA atoms and accumulation policy (docs only)

`docs/options-u7-mma-atoms.md`: what U7 would build now that U3 and U6 are done, and the six rulings it needs. Read at `origin/main` `7c05d3c`. KISS has no clause for any of it (matmul is an order-invariant contraction compared under a tolerance; `MathFidelity` is two-valued), so it is an Unpopped extension to propose upstream when it lands. The note proposes two layers: a plan-level `AccumSpec` growth (TF32, 3xTF32, bf16x3, f16, int32, fp8 fast-accumulate) with accumulate-into-C and a deterministic oracle model held to a declared bound, then a kernel-level `Stmt::Mma` over data-driven `MmaAtom` values whose lane layouts are U6 `Layout`s; WGMMA and `tcgen05` are staged behind U8 and U4 S7. It also records that mixed A/B dtypes need a `StructureKey` version bump (a change other repos see) and recommends deferring that slice. ROADMAP U7 links the note. No code changed; nothing is built.

## `0.42.21` — ROADMAP row U2b for the effects model (docs only)

D6 of `docs/options-u2-lift-declines.md` gets its own row so #113 can close: D1-D5 are built, and the effects model waits for a consumer. No code changed; the version is a placeholder for the PM to allocate.

## `0.42.20` — a concept map of the IR for the KISS kernel-body layer (docs only)

`docs/kiss-kernel-body-concept-map.md`, written for the KISS lane (`jkkstudy`) at the PM's request after CireSnave agreed (2026-11-03) that this IR is source material for a new KISS normative sub-standard with Unpopped as one implementation. Per construct (function and launch, types and expressions, statements, memory spaces, barriers, atomics/fences/the race rule, collectives, MMA atoms, source leaves): the observable behaviour, what is language-common versus target-dependent, and the evidence (oracle, independent references, compiled-C differential, seeded mutants). It says plainly that nothing has run on a device, that the MMA kernel-body construct is a proposal, and lists eleven places where Unpopped decided something KISS might decide differently. Read at `origin/main` `aae2739`. No code changed; the version is a placeholder for the PM to allocate (0.42.19 is S1a, in review).

## `0.42.18` — the `Cluster` scope (additive, ROADMAP U4 S6b-1)

`LaunchShape` gains `cluster: Option<[u32; 3]>` (`with_cluster(dims)`, `#[serde(default)]`): blocks per cluster per axis. The grid must be a multiple of it on every axis and no extent may be zero (`BadLaunch` otherwise). **Checker:** a `Cluster` barrier, fence or atomic scope is admitted only in a launch that has cluster dimensions (`BadBarrierScope`, `SyncUnsupported`, `AtomicUnsupported` otherwise); `Thread` stays refused. **Oracle:** the blocks of one cluster rendezvous at a `Cluster` barrier (`BlockStop::Wait { scope, at }`, `grid_release` returns `Released::{Finished, Grid, Clusters}`); the barrier orders the accesses of that cluster's blocks and no others (a per-cluster epoch in `Edges` and `Stamp`); clusters are independent, so a cluster that finished does not strand another, while a block that finished inside a waiting cluster, blocks of a cluster at different barriers, or a `Device` wait beside a `Cluster` wait are `BarrierMismatch`. A `Cluster`-scope atomic or fence reaches the blocks of its cluster and no further (two atomics whose narrower scope does not contain both threads are a `DataRace`, as for `Block` and `Subgroup`). **Uniformity:** a kernel that holds a `Cluster` (or `Device`) barrier treats `BlockIdx` as divergent, so such a barrier under `if blockIdx == 0` is `BarrierDivergent`. **cpu-c:** a top-level `Cluster` barrier is spelled as a barrier of the whole grid (the `Device` phases of 0.42.14), a valid and stronger schedule since clusters are independent; it gives the bytes the cluster-scoped oracle gives for a race-free kernel. **Still open:** named barriers (a subset of a block with a participant count) wait for a consumer or S7 (`docs/options-u4-s6b-cluster-and-named-barriers.md`). **Tests:** `tests/kernel_cluster.rs` (8: in-cluster visibility, no ordering across clusters, two barriers as two phases, the divergent check, cluster-scope atomics, release/acquire at cluster scope, tiling on the x and y axes, the launch and scope checks), a cpu-c differential, two unit tests of `grid_release`; the conformance test's refused-barrier example is now a `Thread` barrier. Eleven seeded mutants caught: `cluster_of` ignoring x or y (the y one survived until a test read a block in the next cluster along y), the cluster epoch not counted, not ordering, or ordering across clusters, the `Cluster` scope reaching every block, `BlockIdx` uniform for a `Cluster` barrier, the tiling unchecked, the scope admitted without dimensions, a finished cluster released, and a stranded block not detected. The mutant script now prints an anchor that does not match instead of reporting the unmutated run.

## `0.42.16` — the union surveys re-scored (docs only)

`docs/ir-union-rescore.md`: the seven surveys of `docs/ir-union-surveys/` (519 capability rows, written 2026-10-24/25, before the kernel layer) re-asked against `origin/main` `a634b09` (0.42.14). 144 rows changed; each carries the enum variant, rule or test that makes the new answer true. Totals: Yes 29 -> 93, Partial 108 -> 168, No 370 -> 246, n/a 12; the rough coverage index (Yes plus half of Partial, over rows that are not n/a) goes from 16% to 35%. The remaining `No` rows are grouped by what they would take (asynchronous data movement and pipelines 71, matrix units 37, resources and host concerns 36, scheduling recipes 36, tile and fragment abstractions 22, numerics 19, escape hatches 17, unclassified 8; keyword-assigned, so indicative) and tied to ROADMAP rows. The surveys themselves are untouched, and rows that did not change were not re-verified. ROADMAP section 6.7 links the result. No code changed; the version is a patch bump allocated by the PM at the gate (0.42.15, the `Cluster` scope, is in review).

## `0.42.14` — the cpu-c reference runs a top-level `Device` barrier (additive, ROADMAP U4 S6a, the consumer slice)

`unpopped-cpu-c`'s serialized thread loop now spells a `Device` barrier at the top level of a launched kernel's body, as the oracle runs it (0.42.13). The barrier cuts the body into **phases of the whole grid**: every block is resident, so each local and each `Shared` array becomes an array of the grid (`l<i>_all`, `sh<i>_all`), and each phase is one pass over the blocks (`for blk2 { for blk1 { for blk0 {` ascending, as the oracle runs them) in which `l<i>` and `sh<i>` point at the block's own slice, so the block-level code of a phase is exactly what a single block used. The scalar parameters are copied into the locals once, before the first phase. **Refused, typed:** a `Device` barrier anywhere but the top level of the body (inside an `If` or a `For`), and a grid of more than 65 536 resident threads (blocks times threads). `Cluster` and named barriers are still refused (S6b). **Also:** `docs/options-u4-s6b-cluster-and-named-barriers.md`, the options note for the rest of S6 (a `Cluster` scope with cluster dimensions on `LaunchShape`, recommended next; named barriers, recommended to wait for a consumer or S7), and the conformance test that uses a barrier `CpuC` must refuse now uses a `Cluster` one (a `Device` barrier is spelled). **Tests:** `unpopped-cpu-c/tests/kernel_device_barrier_emit_agrees.rs` (7) compiles the C with a host compiler and compares the written buffers with `run_launch` byte for byte: per-block partials then a grid-wide sum, two phases with a `Block` barrier mixed in, a per-thread local and a per-block `Shared` array carried across the barrier on a 3x2 grid, a 3x2 grid with a scalar parameter, the phases and per-grid storage visible in the C, and the two refusals. Seven seeded mutants of the emitter: locals not per block, `Shared` not per block, scalar parameters never set, the resident cap removed, the cap never checked, and the block index built with the grid's x and y extents swapped are caught; setting the scalar parameters in every phase is equivalent (the value is the same each time). The swapped-extents mutant survived two tests whose phase-1 data came from global memory (colliding block slices were harmless there) and a mutant script whose anchor never matched; it is caught once the locals and `Shared` of a 3x2 grid have to persist across the barrier.

## `0.42.13` — a `Device` barrier synchronizes the grid (additive, ROADMAP U4 S6a)

`Stmt::Barrier { scope: Device, .. }` is now admitted by `check_kernel` and run by the oracle. **How:** the launch driver used to run blocks independently, one after another, so it had nothing to wait for. Now every block is resident: blocks run in order, each to its end or to a `Device` barrier (`advance` stops a block when all its threads wait at one `Device` barrier), and when every block waits at the same barrier the grid is released (`grid_released`) and each block goes on with its threads, locals and `Shared` memory as they were. With no `Device` barrier this is the old order exactly. A block that finishes while others wait, or blocks waiting at different barriers, are `BarrierMismatch`. **Memory:** a `Device` barrier orders every access before it before every access after it, whatever the blocks (`Stamp::dev_epoch`), so "each block writes its partial, `Device` barrier, every block reads all partials" is race-free and a `DataRace` without the barrier or with only a `Block` barrier. **Uniformity:** a `Device` barrier's threads are the whole grid, so a kernel that holds one treats `BlockIdx` as divergent: a `Device` barrier under `if blockIdx == 0` is `BarrierDivergent` (the same code with a `Block` barrier stays legal). **Not yet (S6b):** `Cluster` scope (the launch has no cluster dimensions) and named barriers stay `BadBarrierScope`; `unpopped-cpu-c` still spells only `Block` barriers (typed refusal), so its serialized thread loop does not run a `Device` barrier yet (a phase loop over blocks is the next consumer slice). **Tests:** `tests/kernel_device_barrier.rs` (8: the partial/sum kernel race-free with the barrier and a race without it or with a `Block` one, locals kept across the barrier, two barriers as two phases, `Block` and `Device` barriers mixed, a one-block grid, the divergent check, `Cluster` refused) and a unit test of `grid_released`; the exec-scope refusal test now admits `Device`. Seven seeded mutants caught: the device epoch not ordering, not counted, different barriers released together, threads not made runnable, `BlockIdx` taken as uniform, the device flag never set, and a block never stopping at the barrier; an eighth (a finished first block not stranding) was equivalent, and the redundant clause was removed.

## `0.42.12` — a window over any axis (additive, ROADMAP U2 D5, window half)

An `Access::Window` may pool any axis, not only the innermost: the same strided scheme as the scan of 0.42.11. The tensor splits as `(outer, k, inner)` around the pooled axis; a "row" is one `(outer, inner)` pair, its elements sit `inner` apart, the output has the pooled axis's `k_out` and every other extent unchanged, and every input must be full-width dense (no broadcast, contiguous, not reversed). **Gate:** `plan::validate_window` accepts `axis < rank` (an axis outside the rank is rejected, `outside the rank`) and checks the dense inputs for a non-innermost axis. **Oracle:** `eval_window` keeps separate input and output bases and strides. **Lift:** `lift_window_opdef` takes the pooled axis from the op: the window position loop, the bound test and the tap loads all use it, so the kernel is the same statements with the pooled axis in the window position; the launched window lift (`lift_window_opdef_launched`) grid-strides the outermost loop, whose iterations are independent output cells, so it needed no change. An axis outside the rank declines typed. `unpopped-cpu-c` needs no change. **Tests:** `tests/window_axis.rs` holds the oracle to a pool written over explicit coordinates on a `[2, 5, 4]` tensor (`Sum`, a NaN-carrying `Max`, `Mean` with both divisors; two padded, strided geometries; every axis), pins the output extents, and holds the lift to the oracle byte for byte; the compiled-C window differential gains an axis-0 case; the plan unit test that pinned the rejection now pins the admission and the out-of-rank rejection. Seven seeded mutants caught: the oracle's input base, output base, tap stride and store stride each dense, and the lift's output loop, position counter and bound test each on the innermost axis.

## `0.42.11` — a scan over any axis (additive, ROADMAP U2 D5, scan half)

An `Access::Scan` may now scan any axis of its rank, not only the innermost. The tensor splits as `(outer, k, inner)` around the scanned axis `k`; a "row" is one `(outer, inner)` pair and its element `j` sits `inner` apart in the dense layout (along the innermost axis `inner` is 1 and this is the old row walk, unchanged). **Gate:** `plan::validate_scan` accepts `axis < rank`; for a non-innermost axis every input must be full-width dense (no broadcast, contiguous, not reversed), so there is no per-column or per-row operand to index differently; an axis outside the rank is rejected (`outside the rank`). **Oracle:** `eval_scan` walks the rows with the axis stride. **Lift:** `lift_scan_opdef` builds its shape with the scanned axis as the reduced one (the counters already walk every axis), so the kernel is the same statements over a different loop nest; an axis outside the rank declines typed. **Not yet:** the launched lift (`lift_scan_opdef_launched`) still scans the innermost axis only and declines the others (`a scan over a non-innermost axis in a launched scan`), and a window over a non-innermost axis (D5's second half) is still refused. `unpopped-cpu-c` needs no change. **Tests:** `tests/scan_axis.rs` holds the oracle to a scan written over explicit coordinates on a `[2, 3, 4]` tensor (`Sum` and a NaN-carrying `Max`, every axis, all four direction and exclusivity cells), pins an axis-0 scan by hand, and holds the lift to the oracle byte for byte; the compiled-C scan differential gains an axis-0 case; two older tests that pinned the decline now pin the lift and the out-of-rank decline. Six seeded mutants caught: the oracle's base, read stride, store stride and `inner` each wrong, the lift scanning the innermost, and the launched lift accepting any axis.

## `0.42.10` — a running `Mean` scan (additive, ROADMAP U2 D1; an Unpopped extension, not KISS)

An `Access::Scan` may now combine with `Mean`: a running mean. Lane `j` of an inclusive scan is `(x_0 + ... + x_j) / (j + 1)`; lane `j` of an exclusive scan is the sum of the lanes before it over `j`, so **lane 0 is `0 / 0`, NaN** (the mean of nothing, as a mean over an empty run is). A reverse scan counts from the far end. The sum is an `f64` fold and the quotient is taken in `f64` and rounded once at the store; a fused `post` reads the mean as `Reduced(0)`. **Float only:** an integer running mean rounds, so the plan gate rejects it (`requires a float dtype`) and the lift declines (`an integer Mean`). **Not a KISS scan:** KISS-OPS-6.11-0003 takes the monoids `{sum, prod, max, min}` and a running mean is not one; whether KISS accepts, declines or decomposes it is ThinkersJournal/KISS#766, which has no reply, so the PM approved building it as an Unpopped extension (2026-11-03) to be revisited if KISS rules otherwise. **Where:** `plan::validate_scan` admits it at a float dtype (the unit test that pinned the rejection now pins the admission and the integer rejection), the oracle (`eval_scan`, `scan_identity`) folds it, and the serial scan lift (`lift_scan_opdef`) counts the elements folded so far in the `have` local and divides the `F64` accumulator by it (`scan_stored`); `unpopped-cpu-c` needs no change. The **launched** scan lift still declines it (a running mean has no declared bound). **Tests:** `tests/scan_mean.rs` holds the oracle to a running mean written in Rust (F64 and F32, all four direction and exclusivity cells), pins the corpus by hand, and holds the lift to the oracle byte for byte (NaN equal to NaN); the compiled-C scan differential gains a `Mean` case. Six seeded mutants caught: the count ignoring exclusivity, the divisor being the row length, the lift never counting, the lift storing the undivided sum, the launched decline removed, and the plan's float gate removed.

## `0.42.9` — a `Prod` window: the product of the in-bounds taps (additive, ROADMAP U2 D2; an Unpopped extension, not KISS)

An `Access::Window` may now combine with `Prod`. Each output is the product of the in-bounds taps of its window from the multiplicative identity `1`; floats multiply in `f64` and round once at the store, integers wrap at their width, and a skipped (padding) tap contributes nothing, so an edge window multiplies only the taps it has. **This is not a KISS op:** KISS has `avg_pool` and `max_pool` only; the proposal is ThinkersJournal/KISS#767. **KISS#767 was corrected:** it first said KISS left the value of a window with no in-bounds tap unstated, which was wrong; KISS-OPS-6.13-0011 makes such a window inexpressible and Unpopped already declines it (`window_taps`), so the empty product never arises and no padding ruling was needed. **Where:** `plan::validate_window` no longer asserts against `Prod` (the unit test that pinned the rejection now pins the admission), the oracle (`eval_window`) seeds the accumulator at `1` and multiplies, and the serial window lift (`lift_window_opdef`) seeds at `1`; `unpopped-cpu-c` needs no change. **Tests:** `tests/window_prod.rs` holds the oracle to a product written in Rust over the same window arithmetic (F64, F32, and an I32 product that wraps), pins an edge window, and holds the lift to the oracle byte for byte; the compiled-C window differential gains a `Prod` case. Four seeded mutants caught: the oracle's seed `0`, its float and integer products as sums, and the lift's seed `0`.

## `0.42.8` — `Stmt::Fence` runs: release and acquire fences (additive, ROADMAP U4 S5)

Option A of `docs/question-u4-memory-model.md` (CireSnave, 2026-11-03), second half. `Stmt::Fence { scope, order }` was a refused shape; the oracle now runs it by the C++ fence rules on top of 0.42.7's edges (`oracle/kernel_sync.rs`). A **release fence** (`Release`, `AcqRel`, `SeqCst`) snapshots what the thread knows; every later atomic of that thread, whatever its own order, publishes that snapshot on its element (at the narrower of the fence's and the atomic's scope). An **acquire fence** (`Acquire`, `AcqRel`, `SeqCst`) takes in the records of every atomic read the thread made before it. A fence orders no memory of its own. So relaxed message passing (write data; release fence; relaxed flag write | relaxed flag read; acquire fence; read data) is race-free, and a `DataRace` if either fence is missing, wrong (`Acquire` where `Release` belongs), on the wrong side of its atomic, or too narrow for the threads. **Checker:** a `Relaxed` fence (it would order nothing) and the scopes `Thread` and `Cluster` are `SyncUnsupported`; `Subgroup`, `Block`, `Device` are admitted. `SeqCst` is treated as `AcqRel`, as for atomics. A wait made of a relaxed read and an acquire fence is a `CrossBlockWait` like one made of an acquire atomic. `unpopped-cpu-c` emits nothing for a fence (its serial thread loop is one valid schedule). **Tests:** `tests/kernel_fence.rs` (8: the order table, no fences, fence on the wrong side of the atomic, scope reach, a fence covering every earlier read, the named wait, the checker's refusals, a fence outside a launch). Seven seeded mutants caught: release fence ignored, acquire fence taking nothing, a release snapshot that is empty, the fence's scope ignored, a fence-based wait not counted as a wait, a `Relaxed` fence admitted, and (after a test was added for it) the held reads keeping only the last one.

## `0.42.7` — atomic memory order and scope: release/acquire edges in the oracle (additive, ROADMAP U4 S4)

CireSnave ruled option A of `docs/question-u4-memory-model.md` on 2026-11-03 (KISS has no memory-model wording; nothing to defer to). `AtomicRmw` and `AtomicCas` now accept every `MemoryOrder` and the scopes `Subgroup`, `Block` and `Device`; `check_kernel` still refuses `Thread` and `Cluster` (no semantics yet), typed. **The oracle's rule (`oracle/kernel_sync.rs`):** each thread keeps a knowledge clock; a release-class atomic (`Release`, `AcqRel`, `SeqCst`) leaves a record on its element, an acquire-class atomic (`Acquire`, `AcqRel`, `SeqCst`) joins the records into the reader, and a plain access is ordered before a later one when the later thread has acquired from the earlier up to that access (on top of the existing barrier ordering). A relaxed read-modify-write leaves the record alone (it continues the release sequence). An edge needs both atomics' narrower scope to contain both threads. Message passing (write data; release the flag | acquire the flag; read data) is race-free with release/acquire and a `DataRace` with `Relaxed` on either side. **Scope:** two atomics on one element whose narrower scope does not contain both threads are a `DataRace` (a `Block`-scope atomic used by two blocks). **`SeqCst` is accepted and treated as `AcqRel`: the oracle does not model a single total order, so nothing here checks sequential consistency.** **`KernelTrap::CrossBlockWait`:** the oracle runs blocks in order, so a block that runs past the step limit after an acquire-class atomic while later blocks have not run is that wait, named, not a hang (until the `Device` barrier model of S6). A runaway in the last block, or one with no acquire, is still `StepLimit`. **Also:** `run_launch_with_limit` runs a launch with a lower per-thread statement limit than `STEP_LIMIT` (additive; it bounds the interpreter, not the language); `unpopped-cpu-c` is unchanged (its serial thread loop is one valid schedule, so order and scope change nothing there). **Tests:** `tests/kernel_atomic_order.rs` (13: the order table, a `CAS` acquire, a transitive chain, a release sequence continued by a relaxed add, two releasers on one flag, block and subgroup scopes, a narrow-scope release giving no edge to another block, the release access itself ordered, `CrossBlockWait` and its two controls); two refusal tests in `kernel_atomic_cas.rs` and `kernel_atomic_fetch.rs` now refuse `Thread`/`Cluster` instead. Ten seeded mutants caught: acquire never joining, release never recording, the edge-scope guard removed, a record forgetting the releaser's knowledge, `SeqCst` not acquiring, the atomic scope check removed, a `CrossBlockWait` without an acquire, and (after tests were added for them) an off-by-one in the knowledge test, a release clearing other threads' records, and `CrossBlockWait` in the last block.

## `0.42.6` — a `Prod` stage in `Access::RowReduce` (additive, ROADMAP U2 D3)

A row reduction may now have a `Prod` stage. It multiplies the per-element `pre` values along the row from the multiplicative identity `1` (KISS-OPS-6.11-0002) in the stage's `F64` accumulator and rounds once to the compute dtype, like the other stages; a later stage or the epilogue reads the rounded value. **Where:** the plan gate no longer asserts against it (`plan::validate_row_reduce`), the oracle folds it (`eval_row_reduce`: the accumulator starts at `1`, `acc *= e`), and the serial kernel lift (`lift_row_reduce_opdef`) seeds the accumulator at `1`. `unpopped-cpu-c` needs no change (the lifted kernel is ordinary statements). **Still declined:** the launched lift (`lift_row_reduce_opdef_launched`) refuses a `Prod` stage with a new typed reason, because a float product is not order-independent and no bound is declared; the reason string changed from "a Prod or empty stage list" to "an empty stage list" (serial) and the launched text above, so a caller matching the old string needs the new one. **Tests:** `tests/row_reduce_prod.rs` holds the oracle to a product written in Rust (mixed signs, a zero giving `-0`, `0 * inf` giving NaN, all ones, an `F32` overflow, a one-element row so the identity cannot leak), the serial lift to the oracle byte for byte in `F32` and `F64`, a product feeding a later epilogue, and the launched decline; `unpopped-cpu-c/tests/kernel_emit_row_reduce_agrees.rs` compares the compiled C with the interpreter. Four seeded mutants caught: the oracle folding `Prod` as a sum, the oracle's seed `0`, the lift's seed `0`, and the launched decline removed.

## `0.42.5` — `ArgMin` follows KISS: it never selects a NaN while a number exists (fix, ROADMAP U5 P3)

**The 0.42.2 `ArgMin` was a defect against KISS.** It used PyTorch's rule (NaN is the minimum, so the first NaN's index) where KISS-OPS-6.11-0007 makes NaN the **greatest** value in the total order, so `argmin` never selects a NaN while a non-NaN exists. The first ruling (PM, 2026-11-02) chose PyTorch's rule before KISS was read; the PM then ruled that KISS wins. Now: `ArgMax` is the first NaN's index if any (unchanged); `ArgMin` is the first index of the smallest non-NaN, and index 0 when every element is NaN (both ops). Integers are unchanged. **Behaviour change** for any caller that relied on `ArgMin` returning a NaN's index: a row `[1, NaN, 0]` gave `1`, now gives `2`; a row `[NaN, 1, 2]` gave `0`, now `1`. It is a fix to the stated contract, so the version is a patch. `ArgMax`/`ArgMin` are KISS-Ops's `argmax`/`argmin` (the §6.13 table, read from `sort_network`'s index output), so KISS-OPS-6.11-0007 is their authority. **Tests:** the corpus gains an all-NaN row, the reference fold is written from the total order (`greater`), and the kernel loop of `tests/support/arg_loop.rs` and the C differential (`kernel_emit_argmax_agrees.rs`) state the same order. Five seeded mutants of `arg_fold` are caught: the old PyTorch `ArgMin`, `ArgMin` that skips NaN but never replaces a NaN seed, one that never skips an element NaN, and two on `ArgMax` (a NaN accumulator not final; a NaN element not winning).

## `0.42.4` — the cpu-c reference for collectives; a call that reaches a collective is a barrier site (additive, ROADMAP U5 P5)

`unpopped-cpu-c`'s serialized thread loop now spells `Stmt::Collective`. It is a **block-level** construct between two thread loops, like a barrier: the loop before it stores every thread's contribution (`cv<n>[t]`, and the shuffle or broadcast operand `co<n>[t]`), the construct walks the groups of the scope (the whole block, or consecutive runs of the launch's subgroup size: its required minimum, which is the oracle's default; `1` when the launch states none) and writes each lane's result into `l<result>[lane]`, and the next loop starts from there. The rules are the oracle's (0.42.3), written out in C: the shuffles with CUDA's keep-your-own-value rule and the wrapping index, the votes and the ballot mask, the left-fold reduce and the inclusive and exclusive scans (lane 0 of an exclusive scan gets the identity; the first element seeds otherwise), integers wrapping through the unsigned type and floats rounding in their own width. A kernel with a collective takes the barrier's restrictions (no `Return`, no `While` holding it, uniform control: `check_kernel` already proved it), a collective inside a function other than the launched entry is refused typed, and so is a collective value outside `I32`, `I64`, `U32`, `U64`, `F32`, `F64`. **In `unpopped`:** a call that reaches a collective is a barrier site, as one that reaches a `Barrier` is (`kernel_module.rs`): under divergent control, or with a divergent scalar argument, it is `BarrierDivergent`; the oracle runs a collective in a callee (`tests/kernel_collective.rs`). **Tests:** `unpopped-cpu-c/tests/kernel_collective_emit_agrees.rs` compiles the C with a host compiler and compares the written buffer with `run_launch` byte for byte: integer reductions and scans in every op and both scopes (exclusive scans of `Sum`, `And`, `Or`, `Xor`), float reductions and scans with a NaN in one subgroup, every shuffle mode with operands 0, 1, 3 and 9 and broadcasts of lanes 0, 2, 6 and 11 (past the scope wraps), votes and the ballot mask including a float predicate; a seeded `+`-to-`-` mutant of the C is noticed. Ten seeded mutants of the new code are caught: in the emitter, the exclusive scan's lane 0 not the identity, its update not skipped for lane 0, the `And` identity not all ones, shuffle `Up` excluding lane 0, `Idx` clamping instead of wrapping, the ballot's bit order reversed (it survived until the vote input had zeros in an asymmetric pattern), the float `Max` ignoring a NaN element, the float `Sum` as a difference, a subgroup grouped as the block; and in `unpopped`, a call that reaches a collective not counted as a barrier site.

## `0.42.3` — collectives run: shuffle, vote, ballot, reduce, scan, broadcast (additive, ROADMAP U5 P5)

PM ruling 2026-11-02 (4): `Stmt::Collective { kind, value, result, scope }`, a shape since 0.42.0, now runs in the oracle with **full participation** of a `Subgroup` or a `Block`. A collective is a rendezvous like a barrier that also exchanges registers: the resumable evaluator stops each thread at the statement holding its contribution, and when every thread of the scope has arrived the launch driver computes every lane's result (`oracle/kernel_collective.rs`) and puts it in the lane's `result` local. **The rules** (lane `i` of `n`, ascending): `Shuffle` `Idx` and `Broadcast` read lane `operand mod n`; `Up`/`Down`/`Xor` read lane `i - operand`, `i + operand`, `i ^ operand` or keep the lane's own value when there is no such lane (CUDA's rule); `Vote` `All`/`Any` give `1`/`0` as a `U32`, `Ballot` the `U32` mask (a ballot is a `Subgroup` operation, at most 32 lanes); `Reduce` gives every lane the left fold in lane order; `Scan` the prefix fold, inclusive or exclusive (lane 0 of an exclusive scan gets the identity of `Sum`/`And`/`Or`/`Xor`; an exclusive `Max`/`Min` has none and is refused). The folds are `Sum`, `Max`, `Min` and, on integers, `And`, `Or`, `Xor`; a float `Sum` is the left fold, which a device may reassociate (compare within a tolerance). **A collective does not order memory**: it exchanges registers and is not a fence, so accesses on either side of it race unless a barrier orders them. **Checker (`kernel_check/collective.rs`):** a launch is required (`ExecWithoutLaunch`), the scope is `Subgroup` or `Block` (`BadBarrierScope`), the value is an integer, `F32` or `F64`, a lane operand is an integer (`TypeMismatch`), the result local is declared by the statement (a vote's is `U32`, the rest take the value's type), and unsupported combinations are `CollectiveUnsupported` (a ballot over a block, an exclusive `Max`/`Min`, a bit fold of floats, `Mean`, `Prod`, `MaxNum`, `ArgMax`). **A collective must sit in uniform control**, like a barrier (`kernel_uniform.rs`): under a divergent `If` or loop it is `BarrierDivergent`, and a lane that finishes while its scope waits is `BarrierMismatch`. **Not yet:** `unpopped-cpu-c` refuses a collective (typed: "a Collective is not emitted yet"); the block-level C reference is the next slice. **Tests:** `tests/kernel_collective.rs` (11: reductions, bit folds, scans, shuffles of every mode with an out-of-range lane, broadcasts, votes and the ballot mask, a float sum, the divergent refusal, a collective that does not order memory with a barrier control, the checker's refusals), with every expected array written out by hand. Ten seeded mutants caught: a shuffle `Up` as `Down`, `Idx` and `Broadcast` without the wrap, an exclusive scan that includes the lane, `And` as `Or`, the ballot's bit order, a collective that orders memory, a ballot over a block admitted, an exclusive `Max` admitted, and the divergence check removed. Three functions the slice pushed over the 50-line bound were reshaped (`collective_stop`, `status_after`, a split test).

## `0.42.2` — `ArgMax` / `ArgMin` reduce to an `I64` index (additive, ROADMAP U5 P3)

PM ruling 2026-11-02 (3): `ReduceOp::ArgMax` and `ArgMin` in an `Access::Reduction` give the **index** of the extreme, by PyTorch's rule: the **first** index of the extreme, and **NaN wins** (it is the maximum and the minimum for this purpose), so a run with a NaN gives the first NaN's index, and a run of only NaN gives index `0`. The index is the position in the row-major order of the reduced axes: one axis gives that axis's coordinate; all axes give the flat index (`torch.argmax(x)` with no `dim`). The op names its output: `OpDef::out_dtype` must be `Some(I64)` and the post the identity (`assert_valid_out_dtype` admits an `I64` output for `Sum`, `ArgMax` and `ArgMin`). **Refused, typed:** at the plan gate (`PlanError::InadmissibleOpAtDtype`) an arg-reduction without the `I64` output or with a non-identity post, and in a scan, window or row reduction; in the kernel lift (`LiftDecline::UnsupportedForm`) always, because the kernel layer states it as a loop over locals (`tests/support/arg_loop.rs`, the sequential form); the KISS-Ops recipe has no token for it (an honest miss). **Tests:** `tests/reduce_argmax.rs` (5: the oracle against a fold written in Rust at `F32`, `F64` and `I32`, over the last axis, axis 0 and all axes; the corpus pins ties, a NaN first, a NaN in the middle with a larger number after it, an all-negative row and equal zeros; the gate declines; the lift declines; a kernel loop run by the interpreter equals the oracle) and `unpopped-cpu-c/tests/kernel_emit_argmax_agrees.rs` (the same loop compiled as C equals the interpreter, and a seeded `>`-to-`<` flip of the C is noticed). Six seeded mutants caught: the NaN accumulator not final, a NaN element never taking over, ties won by the last element at an integer and at a float dtype, the `I64`-output decline removed, and a scan admitted at the gate. `scan_identity` stays under the 50-line bound.

## `0.42.1` — `MaxNum` / `MinNum` reduce ignoring NaN (additive, ROADMAP U5 P1)

PM ruling 2026-11-02 (5): `ReduceOp::MaxNum` and `MinNum`, shapes since 0.42.0, now fold. A NaN element is skipped and a NaN accumulator is replaced by the next element, so a run with a number in it gives that number's extremum and a run of **only NaN gives NaN** (unlike `Max`/`Min`, which keep a NaN once seen). The first element seeds the fold and a strictly better one replaces it, so the first of two equal zeros is kept, as `Max` keeps it. They reduce in an `Access::Reduction` only, at a float dtype (an integer has no NaN, so there they equal `Max`/`Min`); a scan, window or row reduction declines at the plan gate (`PlanError::InadmissibleOpAtDtype`, "folds in a Reduction only") and in the kernel lift. The kernel lift spells the rule as `if !have { acc = v } else if acc != acc { acc = v } else if v == v && better(v, acc) { acc = v }`, and `unpopped-cpu-c` compiles it. **Tests:** `tests/reduce_maxnum.rs` (5: the oracle against an independent fold at `F32` and `F64` on both axes, the lifted kernel against the oracle, a corpus that tells a NaN-ignoring extremum from a NaN-propagating one, the integer equivalence with `Max`/`Min`, the scan declines); `unpopped-cpu-c/tests/kernel_emit_maxnum_reduce_agrees.rs` (the emitted C against the interpreter, and a seeded flip of the C's NaN probe is noticed). Five seeded mutants caught: the oracle treating `MaxNum` as `Max`, its NaN seed not replaced, the lift treating it as `Max`, the lift probing the element where it means the accumulator, and a scan admitted at the gate (a sixth, dropping the element's `!is_nan` guard, is equivalent: a NaN never compares better). `extremum_step` and `fold_step` stay under the 50-line bound (`nan_arm`, `extremum_fold`).

## `0.42.0` — BREAKING: `ReduceOp` gains `And`/`Or`/`Xor` (built) and `MaxNum`/`MinNum` (shapes); `Stmt::Collective` (shape) (ROADMAP U5)

PM rulings 2026-11-02 on `docs/options-u5-collectives-and-richer-reductions.md`: (1) option A, staged like U4: break the exhaustive enums **once**, behind typed refusals, so the later slices are additive; (2) a custom combine stays at the kernel layer; (3) arg-reductions follow PyTorch; (4) collectives v1 take full participation of the scope; (5) `MaxNum`/`MinNum` ignore NaN and an all-NaN run gives NaN. This release is the one break.

**What breaks** (every exhaustive `match` on these types): `ReduceOp` gains `And`, `Or`, `Xor`, `MaxNum`, `MinNum`, and **is now `#[non_exhaustive]`**, so this is the last release in which adding a `ReduceOp` variant breaks a downstream `match` (a downstream match needs a `_` arm from now on). `Stmt` gains `Collective { kind, value, result, scope }` (`Stmt` stays exhaustive on purpose); new `CollectiveKind` (`Shuffle`, `Vote`, `Reduce`, `Scan`, `Broadcast`), `ShuffleMode`, `VoteKind`, all `#[non_exhaustive]`; `KernelError` gains `CollectiveUnsupported`. **Who is affected:** any crate that matches `ReduceOp` or `Stmt` exhaustively. Read from sibling `origin/main` 2026-11-02, all of which pin `unpopped` 0.40.0 and so see nothing until they upgrade: baracuda has 16 files naming `ReduceOp::`, vulkane 1 file naming it and 1 using `Stmt::`, bonefish 2 files using `Stmt::`; Fuel depends on `unpopped-vocab` only.

**What is new and runs:** `ReduceOp::{And, Or, Xor}` reduce **integers** in an `Access::Reduction` (any axes, `keepdim`; `I32`, `I64`, `U32`, `U64` in the oracle; `I32` and `I64` lift into the kernel layer and compile through `unpopped-cpu-c`). The fold is seeded by the first element, with no identity literal (as `Max`/`Min`). The kernel interpreter gains integer `BinaryOp::{BitAnd, BitOr, BitXor}` (it had none; the CUDA and Slang parsers need them too). **What is refused, typed:** at the plan gate (`PlanError::InadmissibleOpAtDtype`) `MaxNum`/`MinNum` for every access and dtype, a bit op on a float dtype, and a bit op in a scan, window or row reduction; in the kernel lift (`LiftDecline::UnsupportedForm`) the same, and a bit op in a launched (block-parallel) reduction; at `check_kernel`, `Stmt::Collective` (`KernelError::CollectiveUnsupported`); the KISS-Ops recipe has no token for the new ops (an honest miss, as for `Mean`). **Tests:** `tests/reduce_bit_ops.rs` (6: the oracle against an independent fold at four integer widths and both axes, the lifted kernel against the oracle, the corpus tells the three ops apart, the declines), `tests/kernel_collective_shape.rs` (3: every kind refused, the same kernel without it checks, every kind round-trips), and `unpopped-cpu-c/tests/kernel_emit_bit_reduce_agrees.rs` (the emitted C against the interpreter, 12 reductions, and a seeded `^`-to-`|` mutant of the C is noticed). Nine seeded mutants of the new code are caught: the oracle's `Xor` as `Or`, its seed as `0`, the lift's `Xor` as `Or`, its fold that never accumulates, the kernel interpreter's `BitAnd` as `BitOr`, a float bit reduction admitted, a bit scan admitted, `MaxNum` admitted, `Collective` admitted. Source fns touched stay under the 50-line bound (`fold_step` and `eval_int` were reshaped for it).

## `0.41.15` — docs: an options note for U5, collectives and richer reductions (ROADMAP U5)

`docs/options-u5-collectives-and-richer-reductions.md`: five pieces (P1 NaN-ignoring `MaxNum`/`MinNum`, P2 `And`/`Or`/`Xor` and `Any`/`All` reductions, P3 `Access::ArgReduce`, P4 tuple-state custom combines, P5 collectives as kernel-layer statements that rendezvous like a barrier), what exists today, which of them break an exhaustive enum (`ReduceOp` and `Stmt` do, `Access` does not), three options, a recommendation (A, staged like U4: one breaking release behind typed refusals, then additive slices; P4 stays at the kernel layer), and the five rulings it needs. Docs only; no code changes.

## `0.41.14` — docs: the U4 memory-model question for CireSnave (ROADMAP U4 S4, S5)

`docs/question-u4-memory-model.md`: what the oracle should promise for atomic `order` and `scope` and for `Stmt::Fence`, which cannot be built without a decision. It states what the oracle checks today (a race rule over barrier epochs, not a simulation of a machine), then three options: **A**, race classification with release/acquire happens-before edges (recommended, the default if no answer), **B**, ignore order, **C**, explore litmus outcomes; and two sub-questions A forces (a wait on another block's write as a typed trap rather than a hang until the `Device` barrier model exists; `SeqCst` accepted and treated as `AcqRel`, said so in the CHANGELOG). Docs only; no code changes.

## `0.41.13` — a `Shared` array passed to a callee in the C reference (additive, ROADMAP U3 R1 / M5c of `docs/options-u3-calls.md`)

`unpopped_cpu_c::lower_module` now spells `CallArg::Alloc(a)` under a launch: the block's `Shared` array `sh<a>` is passed to the callee's four buffer arguments with a declared one-dimensional shape `{N}` and stride `{1}` (`ash<a>`, `ast<a>`, base `0`), so the callee's buffer parameter indexes it, bounds-checked, exactly as it indexes a buffer, and a callee forwards it to a nested callee as it forwards any buffer. The two helper arrays are declared only when a module is being lowered: a lone launched kernel's C is byte-identical to 0.41.12 (pinned by `a_lone_launched_kernel_gets_no_array_shape_declarations`). Still refused, typed: a `Private` array (a launched entry's allocations are `Shared` only in this emitter, as before), and a callee that holds a barrier under a launch. `tests/kernel_module_emit_agrees.rs` (13 tests) compiles the C and compares it with `run_launch_module` byte for byte: a `Shared` array filled in one callee and mirrored by another across an entry barrier, the array forwarded through a nested callee with the array named rather than the first (a decoy at index 0). Six seeded mutants caught: in the emitter (the array index lost, the helper arrays always declared, never declared) and on the generated C (the extent one too short, the stride zero, the output buffer passed in place of the array).

## `0.41.12` — allocations through a call: a callee's array parameter is the entry's `Shared`/`Private` array (additive, ROADMAP U3 R1 / M4c of `docs/options-u3-calls.md`)

`CallArg::Alloc(a)` now runs: the entry's allocation `a` (`Shared` or `Private`) is passed **by alias** to a callee's buffer parameter, and the callee reads and writes it through `Place::Logical` with its one index. The access is the allocation's, not a global buffer's: bounds-checked against the allocation (`AllocOutOfBounds`), logged by the race detector (`DataRace`, `UninitializedShared`), ordered by the entry's or the callee's barriers, and an atomic on it is the `Shared` atomic. A `Private` array stays the calling thread's own. A callee may forward its array parameter to a nested callee with `CallArg::Buffer`. In the oracle a buffer-map entry at or above `ALLOC_BIND` names an allocation (`ALLOC_BIND + index`), and the allocation operations resolve the index against the **entry's** declarations (`Machine::alloc_k`), since only the entry declares any. **The checker is stricter for this case:** an allocation is passed only to a parameter that declares rank 1 (`Some(1)`), because the callee's index count must be known (a `None` or a higher rank is `CallArgMismatch`); element type and the `Constant`-to-writer rule are as before. Still refused: a callee that declares allocations of its own (run time `Unsupported`), and `unpopped-cpu-c` still refuses an allocation passed to a callee (the C pass-through is the next slice). `tests/kernel_module_alloc.rs` (8 tests: a `Shared` array filled in one call and read in another across an entry barrier, the same without the barrier is caught, a barrier inside the callee orders the array, forwarding to a nested callee, a `Private` array is the calling thread's own, an access past the allocation, the array named rather than the first, the checker's element/rank matching); six seeded mutants (stores or loads not routed to the allocation, the binding's index lost, allocations looked up in the callee instead of the entry, an unknown-rank parameter accepted, forwarding that drops the binding) are all caught.

## `0.41.11` — `lower_module` under a launch: a barrier-free callee reads the thread's ids (additive, ROADMAP U3 R1 / M5b of `docs/options-u3-calls.md`)

`unpopped_cpu_c::lower_module` now accepts a **launched** entry. The entry is spelled by the serialized thread loop as before; a `Call` there is a C call inside one thread's run, and a callee (a plain C function, its locals ordinary variables) takes the thread's ids as six extra arguments `ti0..2`, `bi0..2` (before `res`): `ThreadIdx` and `BlockIdx` are those arguments, `BlockDim` and `GridDim` constants of the entry's launch, and a callee that calls another forwards its own. A function other than the entry that holds a `Barrier` is **refused up front, by name** ("called under a launch"): the thread loop cannot be split in the middle of a C function. Unlaunched modules and `lower_kernel` are unchanged. `tests/kernel_module_emit_agrees.rs` (9 tests now) compiles the C and compares it with `run_launch_module` byte for byte: a callee reading `BlockIdx`/`ThreadIdx`/`BlockDim` on a 2-block grid, ids forwarded through a nested call with a per-thread result, and the barrier-callee refusal. Mutants caught: in the emitter, the ids not passed, the signature without ids, the callee spelling ids from the loop's variables, the barrier-callee guard removed, and the forwarded ids wrong; on the generated C, the thread id passed as the block id, the block id dropped, the block size constant wrong. `function_text` stays under the 50-line bound.

## `0.41.10` — `unpopped_cpu_c::lower_module`: a module as serial C (additive, ROADMAP U3 R1 / M5 of `docs/options-u3-calls.md`)

New public function `unpopped_cpu_c::lower_module(&Module, entry) -> Result<GeneratedKernel, LowerError>`. Each function the entry reaches through calls is a `static int unpopped_cpu_fn_<i>_<name>(...)` in dependency order, taking the arguments a lone kernel takes (a buffer is four C arguments, a scalar one) plus `T* res` when it has a result; the entry is `int unpopped_cpu_kernel_<name>(...)`, spelled as a lone kernel is. A `Call` is a C call: a buffer argument forwards the caller's four arguments (the alias), a scalar is cast and passed by value, the callee's result local is declared up front and stored through `res` on every exit (an early `Return` included), and a nonzero status (`1` out of bounds, `2` zero step) is returned at once by the caller. `CpuC::lower_kernel` of a lone kernel is byte-identical to 0.41.9 (the function text moved into a shared helper). **Refused, typed:** a launched entry (the next slice: ids and the thread loop through a call), an allocation passed to a callee, anything `check_module` refuses. `tests/kernel_module_emit_agrees.rs` compiles the C with a host compiler and compares the written buffers with `oracle::run_module` byte for byte (a result through `res`, a buffer forwarded to the caller buffer it names, an early `Return` with callee locals isolated, a callee out of bounds returning status 1 from the entry, the launched refusal). Eight seeded mutants are caught: five in the emitter (the wrong buffer forwarded, the status check dropped, the result not bound to the caller's local, the scalar argument not passed, the result declaration not hoisted) and three on the generated C (the early-`Return` store, the final store, a swallowed status).

## `0.41.9` — a barrier inside a callee: a call that reaches one is a barrier site (additive, ROADMAP U3 R1 / M4b of `docs/options-u3-calls.md`, Q6)

`check_module` no longer refuses a callee that holds a `Barrier`. Instead it computes, per function, whether it **reaches** a barrier (directly or through its own calls, over the acyclic graph), and the uniformity rule treats a `Call` of such a function as a barrier site: it is `BarrierDivergent` under control that may differ between threads (a divergent `If`/`While`/`For` bound, or after a divergent `Break`/`Continue`), and also when a **scalar argument is divergent**, because the callee was checked assuming its scalar parameters are uniform (buffer and allocation arguments are not scalars; a load from one is divergent in the callee as everywhere). A call's result local is still marked divergent. At run time a thread stopped at a barrier inside a callee keeps its function, locals and buffer binding in the thread's state (`ThreadRun.fn_idx`/`bufmap`) and resumes inside that callee after the release, then returns to the caller's frame. Still refused, typed: a callee with its own launch or a `Shared`/`Constant` allocation, an allocation passed to or declared by a callee (the next slice), a barrier in a callee of an unlaunched entry (`ExecWithoutLaunch`). `tests/kernel_module_barrier.rs` (8 tests: the barrier in a callee orders the block, without it the same exchange is a `DataRace`, the caller's frame and a swapped buffer binding survive the callee's barrier, a divergent call site, a divergent scalar argument, the property is transitive through a nested call, an unlaunched entry); seven seeded mutants (not transitive, the call not a barrier site, a divergent argument ignored, no call reaching a barrier, the thread's function not persisted across the barrier, its buffer binding not persisted, a barrier inside an `If`/loop of a callee not counted) are all caught. `kernel_uniform::stmt` (62 lines since 0.40) is split into `defines`/`control` to stay under the 50-line bound; the 24 `tests/kernel_barrier.rs` tests, which pin the analysis' known over-rejections, pass unchanged.

## `0.41.8` — `run_launch_module`: a launched entry calls plain functions (additive, ROADMAP U3 R1 / M4a of `docs/options-u3-calls.md`)

`oracle::kernel_launch::run_launch_module(&Module, entry, args)` runs a launched entry whose threads `Call` the module's plain functions. In the resumable evaluator a call is a `Frame::Call` on the thread's own stack holding the caller's locals, buffer map and function index; the callee's body runs above it, and the frame is popped (and the result copied to the caller's `result` local) when the body ends or the callee `Return`s (a `Return` now unwinds to the nearest call frame, or ends the thread when there is none). A callee runs on the calling thread inside the entry's launch: it reads that thread's `ThreadIdx`/`BlockIdx` and its accesses are logged against that thread and the caller's buffer, so the race detector sees through a call (N threads writing one element inside a callee are a `DataRace`). `check_module` now checks a callee reachable from a launched entry inside the entry's launch (its ids are legal), still refusing a callee that declares its own launch, a `Shared`/`Constant` allocation or a `Barrier`. **Typed refusals still:** a callee holding a barrier (slice M4b: the transitive divergence check), an allocation passed to a callee or declared by one. `tests/kernel_module_launch.rs` (7 tests: each thread calls with its own arguments, a callee reads the calling thread's ids, the race detector through a call, nested calls and a `Return` ending only the callee, the caller's locals and buffer map after a call, a result reaching the calling thread, the barrier-in-callee refusal); seven seeded mutants (the buffer map not restored, the caller's locals not restored, `Return` ending the whole thread, the callee not checked inside the launch, the callee's locals not fresh, the result dropped, the module not handed to the resumable evaluator) are all caught. `kernel_resume` `step` is refactored (`break_loop`, `unwind_to_call`, `Frame::seq`, `call_stmt`) to stay under the 50-line bound; the existing resume and launch tests pass unchanged.

## `0.41.7` — `oracle::run_module` runs a `Call` (additive, ROADMAP U3 R1 / M3 of `docs/options-u3-calls.md`)

`oracle::run_module(&Module, entry, args)` checks the module with `check_module` (`Malformed` otherwise) and runs the entry on the recursive evaluator, where a `Stmt::Call` is a **frame swap on the one machine**: the callee's function, fresh locals and buffer map replace the caller's for the length of its body and are restored after. A scalar argument is evaluated in the caller's frame and bound by value to the callee's parameter local; a buffer argument binds the callee's parameter to the *root* argument the caller's buffer already names, so a buffer passed by alias is the caller's buffer (two parameters may alias one buffer, a nested call composes); a `Return` ends the callee only; the callee's result local is copied to the caller's `result` local. **Typed refusals:** a launched entry or one with allocations (`Unsupported`, slice M4), an allocation passed to a callee, a callee with allocations, a callee that returns without setting its result local (a definite-assignment check is a later refinement). `run_kernel` and `run_launch` still refuse a `Call`. `tests/kernel_module_run.rs` (6 tests: a result back to the caller, a buffer passed to the caller buffer it names, two parameters aliasing one buffer, callee locals isolated and an early `Return`, a call in a loop and a call inside a call, the typed refusals); six seeded mutants (buffer map ignored, callee locals not fresh, result not copied back, caller frame not restored, scalar argument not bound, the module not checked first) are all caught.

## `0.41.6` — `check_module`: a `Call` is well formed inside a `Module` (additive, ROADMAP U3 R1 / M2 of `docs/options-u3-calls.md`)

`kernel::check_module(&Module, entry)` checks every function of the module and resolves each `Stmt::Call` against its callee: the callee exists (`BadCallee`), the argument count matches (`CallArity`), each argument fits its parameter (`CallArgMismatch`: a scalar of the parameter's type; a caller buffer of the same element type, a compatible rank and a role the caller really has, so a callee cannot write a caller's read-only buffer; a caller allocation of the same element type, one-dimensional, a `Constant` one only for a callee that does not write it), the result local gets the callee's result type (a `TypeMismatch` otherwise, `CallResult` if the callee has none), and the call graph is acyclic (`CallCycle`). A called function is a plain function: no launch shape, no `Shared`/`Constant` allocation, no `Barrier` (a barrier through a call needs the transitive divergence check, slice M4): `CallUnsupported`. **Unchanged:** `check_kernel` alone still refuses a `Call`, and every evaluator (`run_kernel`, `run_launch`) still refuses a module's call, so nothing runs a call yet (M3). New `KernelError` variants `BadCallee`, `CallArity`, `CallArgMismatch`, `CallCycle`, `CallResult` (the enum is non-exhaustive). `tests/kernel_module_check.rs` (8 tests) pins each rule; eight seeded mutants (arity unchecked, cycle undetected, role unchecked, element type unchecked, a result asked of a void callee, a launched callee admitted, only the entry checked, a scalar argument's type unchecked) are all caught.

## `0.41.5` — docs: an options note for `Stmt::Call` and the module checker (ROADMAP U3 R1)

`docs/options-u3-calls.md`: what a callee is at check time and at run time, as recommendations the PM rules on (Q1 the result local, Q2 how a buffer reaches a callee, Q3 the callee's environment, Q4 how a call runs, Q5 what `check_module` checks, Q6 barriers and divergence through a call, Q7 effects) and the five slices M1-M5 with the mutants each must seed. **Q2 is ruled (option b) and built** in 0.41.4 (#244), before the 0.41.x publish. Docs only; no code changes.

## `0.41.4` — `Stmt::Call` takes `CallArg`s; `KernelFn.result` (shape only, ROADMAP U3 R1 / M1 of `docs/options-u3-calls.md`)

PM ruling 2026-11-02 (Q2 of the calls options note, option b): reshape the `Call` of 0.41.0 **before 0.41.x is published**, so 0.41.0's `args: Vec<ScalarExpr>` is never on crates.io and no consumer sees a break. `Stmt::Call.args` is now `Vec<CallArg>`, `CallArg::{Scalar(ScalarExpr), Buffer(u32), Alloc(u32)}`: a scalar by value, a caller buffer parameter or allocation by alias, matched to the callee's parameter of the same position. `KernelFn` gains `result: Option<u32>` (the local a `Call` receives; `#[serde(default)]`, so an older serialized kernel reads back with `None`) and `with_result`. **Still shape only:** `check_kernel` refuses a `Call` with `CallUnsupported` (pinned by `tests/kernel_call_shape.rs`, which also round-trips a module with all three argument kinds and the `result` default). Nothing in a sibling builds a `Call` (the vulkane and bonefish tests build only `Barrier`/`AtomicRmw`). The module checker, the call semantics and the evaluators are slices M2-M5 of the note.

## `0.41.3` — `Stmt::AtomicCas` runs (additive, ROADMAP U4 slice S3)

The shape was reserved by 0.41.0 and refused; this lifts the refusal. `AtomicCas { place, expected, desired, old, order, scope }` compares the element with `expected` and, if they are equal, stores `desired`, as one indivisible step, and hands back the value it found (into `old`) either way. **Admitted form:** an integer element of a `ReadWrite` global buffer or a `Shared` allocation, `expected` and `desired` of the element's type (a mismatch is `TypeMismatch`), `Relaxed` order and `Device` scope; a float element is `AtomicUnsupported` (compare-and-exchange is integer only). The oracle logs a CAS as an atomic access (it races only with a plain access) and runs it in the global and the `Shared` path through one step function shared with `AtomicRmw`; `unpopped-cpu-c`'s serialized thread loop spells it as `if (old == e) place = d;` and binds `old`. Which thread wins a contended CAS depends on arrival order, which the IR does not specify, so `tests/kernel_atomic_cas.rs` asserts properties (exactly one winner of a CAS from zero, a failed CAS leaves the cell and reports what it found, a CAS loop reaches the maximum, a `Shared` CAS has one winner, the refusals, a CAS racing a plain access), and two cpu-c tests compile the C and compare it with the interpreter. Also: `check_stmt`, `check_atomic` and `eval_int` (80, 57 and 70 lines since 0.41.0) are split under the 50-line Codacy bound. Seeded mutants all caught: a CAS that always writes, never writes, compares with `!=`, leaves `old` unstored (the interpreter and the C), and a checker that accepts a float element; the emitted C with `==` as `!=` is caught; the emitted C with `old` unbound is caught by the CAS-loop test not terminating (a hang, not an assertion).

## `0.41.2` — the cpu-c kernel emitter spells a launch as a serialized thread loop; `Lowering::exec` (additive, ROADMAP U4 / I3)

PM-approved 2026-11-02 (the first consumer of the U4 shapes and the I3 oracle promise). `unpopped-cpu-c`'s `lower_kernel` now accepts a kernel with a `LaunchShape`: serial C that runs the blocks in order and, in a block, the threads in order, splitting the thread loop at each `Block` barrier (a barrier-holding `If` or counted `For` is spelled once around its phases, its condition or bounds read at thread 0 because `check_kernel` proved them uniform). `Shared` allocations are per-block arrays; execution ids `ThreadIdx`, `BlockIdx`, `BlockDim`, `GridDim` are spelled from the launch; an `AtomicRmw` (all seven combines, the old value) is a plain read-modify-write. New in `unpopped`: `Lowering::exec` / `LoweringBuilder::exec`, the seam that spells an `Exec` leaf (default: the same in-band decline as before, so no existing emitter changes). **Refused, typed:** a barrier of any scope but `Block`; a `While` holding a barrier; a `Break`/`Continue` leaving, or a `Return` in a kernel with, a barrier; `Private`/`Constant`/dynamic allocations; subgroup and cluster ids; a block over 1024 threads; `AtomicCas`, `Fence`, `Call`. An unlaunched kernel's C is byte-identical to 0.41.0. `tests/kernel_launch_emit_agrees.rs` compiles the C with a host C compiler and compares written buffers with `run_launch` byte for byte (a shared histogram with two barriers, the block-tree reductions across six geometries, 3-D ids, the six associative combines, the launched integer scatters, an early `Return`) and holds `Exchange` and the fetch-add old value to the properties the IR promises, not to the order. `tests/lowering_exec_seam.rs` pins the seam. Eight seeded mutants (the barrier not splitting the loop, `BlockIdx` as `ThreadIdx`, a dropped modulo in `ThreadIdx(1)`, atomic `Max` as `Min`, the old value not stored, the block `For` counter not broadcast, `Return` leaving the kernel, the seam ignoring the id) are all caught.

## `0.41.1` — docs: an options note for what remains of U3 (ROADMAP U3)

`docs/options-u3-remainder.md`: the four open items (`Stmt::Call` with a module type, pointer values, texture and tensor spaces with texture/sampler resources, `ProgramModel`/`BlockSpmd` lowering), each with the gap rows that list it, the measured need, and whether it breaks. Recommendation, ruled the same day: `Stmt::Call` rides U4's one `Stmt` break (built in 0.41.0, #241); a `program_model` declaration field is additive; pointer values (byte-offset load and store first), textures (Fuel measured 0 of 192 sampling kernels) and the `BlockSpmd` lowering wait for a consumer. The note itself changes no code.

## `0.41.0` — BREAKING: `Stmt` takes the shapes U4 needs once; `AtomicRmw` returns the old value and has `And`/`Or`/`Xor`/`Exchange` (ROADMAP U4 slice 1)

PM ruling 2026-11-02 on `docs/options-u4-sync-and-atomics.md`: option B, break `Stmt` once and stage the semantics behind typed refusals, so the later U4 slices are additive. **What breaks** (every exhaustive `match` on `Stmt`, every constructor of these statements): `Stmt::Barrier` gains `kind: BarrierKind` (only `Full`); `Stmt::AtomicRmw` gains `old: Option<u32>`, `order: MemoryOrder` and `scope: Scope`; `Stmt::AtomicCas { place, expected, desired, old, order, scope }` and `Stmt::Fence { scope, order }` are new. `Stmt::barrier(scope)` and `Stmt::atomic_rmw(op, place, value)` build the 0.40 forms. **What is new and runs:** an `AtomicRmw` with `old` set stores the element's previous value in that local (the order the threads reach the element is unspecified, so tests assert properties: a fetch-add of 1 over `n` threads returns a permutation); `AtomicOp` gains `And`, `Or`, `Xor` and `Exchange` (additive, `AtomicOp` is non-exhaustive); an `F32`/`F64` `Exchange` is admitted, a float `And`/`Or`/`Xor`/`Max`/`Min` is not; the `old` local is thread-divergent for the barrier check. **What is reserved and refused, typed:** an `order` other than `Relaxed`, a `scope` other than `Device` (`KernelError::AtomicUnsupported`), `AtomicCas` (`AtomicUnsupported`) and `Fence` (new `KernelError::SyncUnsupported`). `unpopped-cpu-c`'s kernel emitter refuses the new statements as it refused the old ones (it emits no launches). **Who is affected:** any crate that matches or builds `Stmt::Barrier`/`Stmt::AtomicRmw` (the checks run against sibling `origin/main`: vulkane and bonefish build them only in tests that pin the typed decline). **`Stmt::Call { callee, args, result }` and `Module { fns }` are in the same break** (PM ruling 2026-11-02 on `docs/options-u3-remainder.md`: the callee is a `KernelFn` in a `Module`, so downstream breaks once); `check_kernel` refuses a `Call` with the new `KernelError::CallUnsupported` until the module checker and the call semantics land, and `tests/kernel_call_shape.rs` pins that, a module round trip and one mutant (a checker that accepts it). `tests/kernel_atomic_fetch.rs` (9 tests) pins the semantics and the refusals; nine seeded mutants (the old value not stored, the new value returned, the shared path returning the new value, `Exchange` keeping the old, `Or` as `And`, the old local not divergent, the order not checked, the scope not checked, a float `Max` admitted) are all caught.

## `0.40.22` — docs: an options note for U4 (synchronization and atomics); the U3 and U4 ROADMAP rows corrected

`docs/options-u4-sync-and-atomics.md`: what the kernel layer has for barriers and atomics, what the union surveys list as missing, which emitter lanes could use a slice (measured: none implements the kernel-layer path for these statements today; bonefish has named a future `sycl::atomic_ref` spelling), the seven IR shapes a slice adds with whether each breaks `Stmt` consumers, three slicing options and a recommendation (break `Stmt` once, stage the semantics behind typed refusals). Nothing is built; it needs a ruling. ROADMAP U3 said "open, after U2" although its spec, capability types, resource map and row 4 are done; the row now says what is done and what is open. No code change.

## `0.40.21` — docs: ROADMAP X7 retraction (0.40.20 said two survey docs state no ref)

The X7 row merged in 0.40.20 said `thunderkittens.md` and `slang.md` do not state the ref their line cites are into, that a header line was the fix, and that `u3-row3-resource-map-and-frontend.md` had a stale `Frontend` description left over. All three were wrong: `thunderkittens.md` gives the commit it read (`a575e66`), `slang.md` gives its fetch date (2026-10-24, no SHA), and `u3-row3` section 1 is headed "read from `origin/main` (4b5bedc, 0.32.24)", so each is a dated reading. My search had looked for the wrong wording ("read at"). The row now says so and that nothing remains for X7. The 0.40.20 line-cite fixes themselves stand. No code change.

## `0.40.20` — docs: stale line cites named or dated (ROADMAP X7)

X7 audited: of 83 line cites with an identifier beside them, the survey docs and `idiom-lifting-design.md` pin their own ref by design and are left alone; the live cites that had drifted now name the symbol and date the line (`classify_vec_width` in ROADMAP C6, `normative-seams.md`, `deferred.md`; `Access` and `AccumSpec` in `groupshared-sizing.md` and `ir-union-design.md`; the removed `CUDA_RESIDUE` cite; a `recipe.rs` comment). ROADMAP X7 records the audit, the method's limit (a window test, then reading) and what remains. No code change.

## `0.40.19` — the plan oracle evaluates `U32` and `U64` reductions; an integer `Mean` reduction is a typed decline (ROADMAP E19)

`oracle::evaluate` now folds `Sum`, `Prod`, `Max` and `Min` at `U32` and `U64` by the same rule as the other integer dtypes (wrap at the dtype's width, `Max`/`Min` exact), with values above `i32::MAX` and `i64::MAX` in `tests/oracle_narrow_int_reduction.rs`; with it every integer dtype is in scope for those four folds.

PM ruling 2026-11-01 (option b): an integer `Mean` reduction has no defined semantics (no rounding rule for the quotient), so the plan gate now declines it with a typed `PlanError::InadmissibleOpAtDtype` at every integer dtype. **A tightening:** such an op used to plan and then panic in the oracle or the emitter's assert; a float `Mean` and the other integer folds are unchanged. No new semantics until an emitter lane needs them. `tests/integer_mean_is_declined.rs` (red first) pins both halves; three seeded mutants (the decline also hitting a float `Mean`, no decline at all, `U64` dropped from the oracle) are caught.

## `0.40.18` — tests: the any/all/count reductions at narrow integer dtypes agree with the host (ROADMAP E19 tail)

`tests/oracle_narrow_int_predicate_reductions.rs`: the heterogeneous-output shapes the plan gate's rule 4 admits (`count` = `Sum` of `in != 0` with an `I64` output; `any`/`all` = `Max`/`Min` of `in != 0` with a `Reduced(0) != 0` post and a `U8` output) at `I8`, `U8`, `I16`, `U16` through `oracle::evaluate`, against references computed on the host (rows of all zero, one nonzero, all nonzero, and values nonzero only above the low byte). It passed on its first run, so it was mutation-checked: integer `Max`/`Min` swapped, `CmpNe` compared at 8 bits, and an integer `Sum` that drops its elements are all caught. No code change; this closes the untested tail 0.40.16 named.

## `0.40.17` — docs/tests: no in-repo tolerant-band migration is pending (ROADMAP C5)

The 0.40.15 ratchet table and ROADMAP C5 said the remaining hand-written tolerant bands in `complex_domain` were "to migrate" to `compare_for_plan`. They are not: every remaining site is a test of `compare` on hand-built buffers (there is no plan, so `compare_for_plan` cannot apply) or a pattern in a test of the derivation's own output. The ratchet table's reasons and the ROADMAP row now say so; no behaviour change.

## `0.40.16` — the plan oracle evaluates integer reductions at `I8`, `U8`, `I16` and `U16` (additive, ROADMAP E19)

`oracle::evaluate` panicked on any integer reduction narrower than `I32` ("integer reduction dtype I8 out of scope"), so openclownfish X2 PR1 (#33), which lifts narrow-integer elementwise ops and scans, could not check a narrow reduction against the reference. It now evaluates `Sum`, `Prod`, `Max` and `Min` at `I8`/`U8`/`I16`/`U16` by the IR's own rule: arithmetic at an integer dtype wraps at the dtype's width, so a `Sum` is the wrapping fold and a `Prod` the wrapping product (the accumulator is exact `i128` and the store wraps, which equals wrapping at every step for `Sum` and `Prod`), and `Max`/`Min` are exact. `tests/oracle_narrow_int_reduction.rs` compares the oracle with the host's own `wrapping_add`, `wrapping_mul`, `max` and `min` over the native types, with values chosen to overflow; it was committed failing first. Integer `Mean` and the dtypes `U32`/`U64` are still out of scope (the same panic). The plan gate is unchanged. Not covered by this test: a heterogeneous-output narrow reduction (the any/all/count shapes); those now reach the oracle instead of panicking at the dtype check and are unverified here.

## `0.40.15` — `oracle::compare_for_plan`: the band a cell is entitled to, not one the caller picks (additive, ROADMAP C5)

PM ruling 2026-11-01 (option A + D + C of the C5 options note). `oracle::compare_for_plan(expected, actual, plan, operands)` derives the band with `required_fidelity` and compares under it, so there is no band argument to widen; `compare_for_plan_with_exactness` takes what a device measured. `compare_for_plan_within(.., band)` accepts a caller's band only if it is no looser than the entitlement (a tighter one is applied, a looser one is an `Err` that says so; a tolerant band against a bit-exact entitlement is looser, and so is a band larger in either tolerance). When `required_fidelity` declines (a target with no accuracy table, an unrateable body) both return `"no entitlement"` instead of guessing; the caller then chooses a band and calls `compare` knowingly. `compare` itself is unchanged, so nothing breaks. `tests/fidelity_literals_ratchet.rs` counts the textual uses of the tolerant `Fidelity` constructor in every tracked `.rs` file (from `git ls-files`, a directory walk of `crates/` otherwise, and it says which ran) and fails on any file above or below its table entry, so a new hand-written band needs a stated reason and the table only tightens. The breaking `Entitled` type (option B) is revisited if the ratchet shows callers still loosening. `tests/compare_for_plan.rs` (6 tests) and the ratchet were committed failing first; six seeded mutants are caught (a bit-exact entitlement never looser, the looser check skipped, only one of the two tolerances compared, a missing entitlement guessed as bit-exact, a new literal in an unlisted file).

## `0.40.14` — docs: an options note for compelling callers to use `required_fidelity` (ROADMAP C5)

`docs/options-compelled-fidelity.md`: measured counts of hand-picked `Fidelity` literals and `compare` call sites in Unpopped and the sibling repos (predicate and refs stated), the one asymmetry that shapes the fix (a band tighter than the entitlement is harmless, a looser one is the defect), four options, and a recommendation (`compare_for_plan` that derives the band, a refusal of a looser caller band, a ratchet test). Nothing is built; it needs a ruling. No code change.

## `0.40.12` — lift an N-D global-id elementwise store and a 2-D row loop from OpenCL C (additive, ROADMAP E18 part 2)

`convert::lift_elementwise` accepts a row-major flat index built from identifiers, `*`, `+` and parentheses (`out[y * w + x] = a[y * w + x] + b[y * w + x]` with `x`, `y` from `get_global_id`): every read must carry exactly the store's index text, so a read flattened differently (`b[x * w + y]`, transposed) still declines. The op is the same pointwise `OpDef` the 1-D store gives; the rank lives in the structure key. `convert::lift_reduction` accepts a 2-D row loop, `out[r] = acc` after `for (c = 0; c < n; ++c) acc += in[r * n + c]`, as the last-axis reduction, only when `r` is declared as `get_global_id(0)` and the read index is exactly `r*n+c` for the loop variable and bound; a read that ignores the row, or a row taken from `get_global_id(1)`, declines. `tests/opencl_idioms_lift.rs` takes openclownfish's snippets (written failing first); three seeded mutants, two caught and one equivalent (accepting `-` in a flat index changes nothing, because equal texts are pointwise whatever the operator). This completes ROADMAP E18.

## `0.40.11` — integer `Select` and comparisons per backend, so an integer `Rem` composes (additive, ROADMAP E16)

Under `Backend::total_integer_ops` the plan gate now also admits an Elementwise `Select` and a comparison (`CmpEq` .. `CmpGe`) at `I32`/`I64`/`U32`/`U64`, which is what `docs/int-div-shift-semantics.md`'s integer `Rem`, `Select(b == 0, 0, a - (a / b) * b)`, needs (Rockfish#31 could not spell it). A backend that does not opt in is refused exactly as before; Baracuda, Vulkane and openclownfish are unaffected and opt in separately. The kernel interpreter's integer evaluator gains `Select` (the one arm taken, the condition tested `!= 0`). The exactness of 64-bit integer comparisons in the plan oracle, which this relies on, is 0.40.10.

`tests/kernel_int_div_shift_lift_agrees.rs` now also runs `Rem` and all six comparisons at the four dtypes, plan oracle against lifted kernel, over the full cross product of boundary values; `tests/integer_div_gate_is_opt_in.rs` and a gate-level unit test pin the unchanged refusal. Seeded mutants: the `Select` arm and the comparison arm ignoring the flag, and an inverted kernel `Select`, are caught.

## `0.40.10` — FIX: the plan oracle's integer `Max`, `Min` and comparisons are exact above 2^53

`oracle::evaluate` took `Max`, `Min` and every comparison at an INTEGER compute dtype through `f64`, which holds an integer exactly only up to 2^53. At `I64`/`U64` that is a **silent wrong value**: `max(2^53 + 1, 2^53 + 1)` came out `2^53`, and `i64::MAX == i64::MAX - 1` came out true. They are now exact `i128`. The unit test `oracle::int64_exactness_tests` compares the oracle with the host's own integer operators over `Max`, `Min` and all six comparisons at both dtypes and fails before this change.

**Reach, measured at 0.40.8 (`b31af2b`):** no published plan could reach it. The plan gate refuses an integer elementwise `Max`/`Min` and an integer elementwise comparison, and the reduction-predicate comparison admits only leaves against 0 or 1. The wrong value was latent in the oracle and was found while testing the integer `Rem` work (which admits comparisons per backend); it is fixed here first, on its own, because it is a correctness fix. Older versions were not measured. A hand-built plan that bypasses the gate would have hit it.

## `0.40.9` — lift a `Mean` post and exclusive/reverse scans from OpenCL C spellings (additive, ROADMAP E18 part 1)

`convert::lift_reduction` recognises `out[0] = acc / (float)n` after `acc += in[i]` over `i < n` as `ReduceOp::Mean`; the divisor must be the loop bound, so `acc / (float)k` for any other `k` still declines. `convert::lift_scan` reads `out[i] = acc; acc += in[i];` (the store before the update) as exclusive and a `for` counting down to zero (`i >= 0` with `--i`, `i--` or `i -= 1`) as reverse; the two compose. A descending loop that stops anywhere else is declined rather than read as the forward scan, which it would otherwise have been silently. Forward inclusive scans are unchanged. `tests/opencl_idioms_lift.rs` takes openclownfish's snippets as input and parses them with `tree-sitter-cpp` (a new dev-dependency: `in` and `out` are keywords in the Slang grammar). The N-D `get_global_id(d)` and 2-D row-loop idioms are the next E18 PR.

## `0.40.8` — the plan-level oracle evaluates integer `Div` by the total rule (fix, ROADMAP E16)

`oracle::evaluate` carried `unreachable!("integer Div is refused at the plan gate")` for an integer `Div`. 0.40.7 let a backend that declares `Backend::total_integer_ops` past that gate, so a plan for such a backend panicked in the oracle. It now follows `docs/int-div-shift-semantics.md` (single source; not restated): the same rule the kernel interpreter has, written separately. `tests/kernel_int_div_shift_lift_agrees.rs` runs `Div`, `Shl` and `Shr` at `I32`/`I64`/`U32`/`U64` over the full cross product of boundary values through the plan oracle and the lifted kernel, byte for byte; two seeded mutants (a zero divisor giving 0, floor instead of truncating division) are caught. The gate is unchanged, and so are Baracuda, Vulkane and openclownfish (not opted in).

**Found while testing, not fixed here:** an integer `Rem` has no IR form, and its `Select` composition is refused at the plan gate at an integer dtype ("v1 select is float-only"), so a backend cannot be handed a `Rem` through `try_generate` yet (ROADMAP E16).

## `0.40.7` — integer `Div` and `ConstInt` at an integer compute dtype, per backend (additive, ROADMAP E16)

New defaulted `Backend::total_integer_ops(&self) -> bool` (`false`). A backend returning `true` declares that its `arith`/`binary`/`const_int` seams spell integer `Div`, `Shl`/`Shr` and integer constants by the total rule in `docs/int-div-shift-semantics.md` (the single source; not restated here). `try_generate` and `generate_variants` then admit an Elementwise integer `Div` at `I32`/`I64`/`U32`/`U64` and a `ConstInt` leaf at an integer compute dtype; new `plan::try_build_plan_for` and `plan::build_plan_for` take the backend. `try_build_plan` and `build_plan` are unchanged and still refuse both. A defaulted trait method breaks no implementor, so this is additive.

**Baracuda, Vulkane and openclownfish are unaffected**: they do not override the method, so they are refused exactly as before and must opt in separately, each after adopting the guards and the boundary vectors. **Rockfish is the first opt-in.** `tests/integer_div_gate_is_opt_in.rs` pins the unchanged refusal of a backend that does not opt in.

## `0.40.6` — docs: two stale line cites in `ondevice/README.md` (ROADMAP X7, part)

`contract.rs:245` is now `contract.rs:345` (the `op.n_outputs() > 1` guard) and `pattern.rs:229` is now `pattern.rs:260-261` (the `Access::Elementwise` guard), each named by what it guards so the next drift is readable. No code change.

## `0.40.5` — docs: ROADMAP E18 (OpenCL C idioms for `convert.rs`) and the C5 caller count

ROADMAP gains E18 (openclownfish X1: a `Mean` post, exclusive/reverse scan spellings and N-D `get_global_id`/2-D row loops, each a new recognizer; `Frontend` has no idiom hook). C5 now carries the count: zero non-test callers of `oracle::required_fidelity` at `496c192`. No code change.

## `0.40.4` — float `AtomicRmw::Add` (F32/F64) and a launched float Scatter add (additive)

`Stmt::AtomicRmw` admits `Add` on an `F32`/`F64` element (global buffer or `Shared`); float `Max`/`Min` stay refused. **Accumulation order is unspecified** (PM ruling 2026-11-01, option A): a result is defined only inside the band `gamma_(n-1) * sum(abs)` with `n` = the cell's hit count plus the initial value (`docs/ir-kernel-layer.md` section 5a, which also records that this band deliberately differs from KISS-CONTRACT-6.8-0012 as clause-pinned in KISS#759). `lift_scatter_opdef_launched` now accepts an `F32`/`F64` `AtomicAdd` destination; an `F16`/other float destination still declines. Tests: `tests/kernel_parallel_float_scatter_band.rs` (every cell in the band on five geometries, untouched cells exact, two host orders differ yet both in the band, a dropped update falls outside), `tests/kernel_atomic_rmw.rs`.

## `0.40.3` — docs: panic text as a cross-repo API, measured (ROADMAP C11)

`docs/normative-seams.md` section 6 now records a measurement (predicate, refs, per-repo counts, what it does and does not show) in place of the reported 34. No code change.

## `0.40.2` — `AtomicRmw` on a `Shared` allocation (additive)

`Stmt::AtomicRmw` now also accepts a `Place::Alloc` into a `Shared` allocation (integer element, relaxed, same race rule as a global element: an atomic conflicts with a plain access, never with another atomic). `Private` and `Constant` allocations are refused (`KernelError::AtomicUnsupported`). The interpreter traps an atomic on a `Shared` element nothing has stored (`UninitializedShared`). No existing kernel changes meaning. Tests: `tests/kernel_atomic_shared.rs` (a block counter; the barrier after the init and the barrier before the read each deleted is a `DataRace`; the refusals).

## `0.40.1` — one author for the window output-extent rule (no behaviour change)

`window_taps::window_out_extent` now calls the same function as `shape::windowed_extent` (a crate-private `windowed_extent_wide` over `i64`), instead of restating the rule: the reader-side tap check and plan shape inference cannot drift. The only difference is that the arithmetic now saturates on an adversarial extent instead of overflowing. Test: `tests/window_extent_has_one_author.rs`.

## `0.40.0` — Breaking: `Stmt::AtomicRmw`; E1d-6: `lift_scatter_opdef_launched`

**Breaking.** `kernel::Stmt` is exhaustive on purpose and gains a variant, `AtomicRmw { op: AtomicOp, place, value }` (new `AtomicOp { Add, Max, Min }`, new `KernelError::AtomicUnsupported`). A consumer that matches `Stmt` exhaustively must handle it (in this repo: `check_kernel`, the uniformity analysis, the interpreter and its resumable stepper, and `unpopped-cpu-c`, which refuses it as it refuses a `Barrier`). Semantics: relaxed, device-wide, global integer buffer element, no return value; two atomics never race, an atomic and a plain access to one element do (`docs/ir-kernel-layer.md` section 5a). Consumers checked: the only code outside this repo that names `Stmt` is a Vulkane test that pushes a `Barrier`; it does not match exhaustively.

New `kernel_lift::lift_scatter_opdef_launched(op, dtype, rank, block, grid)`: the source's outermost axis is a grid-stride loop and every combine is an `AtomicRmw`; integer `AtomicAdd`/`AtomicMax`/`AtomicMin` are bit-exact against the serial scatter for every `grid`/`block`; `Assign` and a float add decline. Tests: `tests/kernel_atomic_rmw.rs`, `tests/kernel_parallel_scatter_agrees.rs`.

## `0.39.3` — E1d-6: `lift_gather_opdef_launched` (additive)

New `kernel_lift::lift_gather_opdef_launched(op, dtype, rank, block, grid)`: the gather's outermost output axis is a grid-stride loop; bit-exact against the serial gather for every `grid`/`block` and every out-of-range policy. (A launched Scatter follows in 0.40.0, with the atomic statement it needs.) Tests: `tests/kernel_parallel_gather_agrees.rs`.

## `0.39.2` — E1d-5: `lift_scan_opdef_launched`, a chunked block scan; E1d-6: grid-stride `lift_window_opdef_launched`, `lift_im2col_opdef_launched`, `lift_contraction_opdef_launched` and `lift_row_sort_opdef_launched` (additive)

`unpopped-cpu-c` now ships a `README.md` (the publish warned that it had none).

New `kernel_lift::lift_scan_opdef_launched(op, dtype, rank, block, grid)`: one block per row (blocks stride over the leading axes; with none, block 0 does the one row), the innermost axis scanned in three phases. Thread `t` takes the contiguous chunk `[t*c, min(t*c + c, n))` of scan positions (`c = ceil(n / block)`, ascending or descending for a reverse scan), folds it into a total, the totals go through a Kogge-Stone inclusive scan in `Shared` (`Barrier`s around each round), and each thread re-walks its chunk from its offset and writes the prefix exactly as the serial scan does (exclusive, inclusive, a fused post on the prefix rounded once). Integer `Sum`/`Prod`/`Max`/`Min` and float `Max`/`Min` equal the serial scan's bytes; a float `Sum` meets the E1d-2 bound for every output, equals the written order bit for bit, is reproducible and grid-independent, and at `block = 1` equals the serial scan; a float `Prod` and `Mean` decline. `scan_pass` in `kernel_lift.rs` now shares its load/pre-map step (`scan_loads`) with the new lift. Tests: `tests/kernel_parallel_scan_agrees.rs` (six order-independent kinds in four direction/exclusivity combinations on six geometries; the written order; the bound per prefix; no leading axis; a fused post; the declines; a dropped tree round, chunks that run to the end of the row, and two seeded production mutants each seen). **E1d-6.** `lift_window_opdef_launched`, `lift_im2col_opdef_launched` and `lift_contraction_opdef_launched` (batch or `M` axis, each thread the serial `k`-ascending accumulation) and `lift_row_sort_opdef_launched` (rows; a rank-1 sort declines) make the outermost output axis a grid-stride loop (the shared `grid_stride_outermost`, which `lift_elementwise_opdef_launched` now also uses); every output cell is computed from its own taps in the serial order, so all three are bit-exact against the serial kernels for every `grid` and `block`. Tests: `tests/kernel_parallel_grid_stride_agrees.rs` (every pool kind with and without `count_include_pad`, an im2col with batch, channels, stride, padding and dilation, a plain and a batched matmul, a row sort with values and indices in both orders over ties/NaN/both zeros, five geometries including more threads than cells and a non-power-of-two block; an unstrided loop and a wrong start are seen, the former by the race checker). Also records the wavefront ruling below in the docs.

## `0.39.1` — the plan-level oracle takes a shift count modulo the width (openclownfish#26)

`oracle::evaluate` on an integer `Shl`/`Shr` used to answer `0` (`Shl`) or the sign fill / `0` (`Shr`) for a count outside `0..width`; only the kernel interpreter and the cpu-c kernel emitter modelled rule 3 of `docs/int-div-shift-semantics.md` (count read as unsigned bits, modulo the promoted width: 64 for 64-bit types, 32 for every narrower one). A backend that adopted the ruled guards therefore disagreed with the referee on every out-of-range count (found by openclownfish's differential test). The oracle now follows the rule: `1 << 32` at `I32` is `1`, `-8 >> 32` is `-8`, a count of `-1` reads as `W - 1`. Inputs inside `0..width` are unchanged, and the plan gate still states the caller contract for emitters that have not adopted the guards. Tests: `tests/oracle_shift_counts_follow_the_ruled_rule.rs` (`I32`/`U32`/`I64`/`U64`, `Shl` and `Shr`, six values by eight counts through `oracle::evaluate`, against the host's `wrapping_shl`/`wrapping_shr`; red before the change at `1 << 32`), and the inline `integer_bitwise_and_shift_ops_wrap_at_the_promotion_width` expectations are updated.

## `0.39.0` — Breaking: a window with no in-bounds tap is declined, not answered with the monoid identity (KISS-OPS-6.13-0010/-0011)

CireSnave board 345 "B" (KISS 0.6.53, KISS#751): an output window must have at least one tap on a real input element (`p = o*stride - pad_lo + kk*dilation` inside `[0, k_in)`), a producer must not write a shape that breaks it and **a reader must decline it**. The plan gate's `2*pad <= dilation*(size-1) + 1` assert does not enforce this at dilation > 1 (control `n=1, k=2, d=2, s=1, p=1` passes it and its one window has no real tap), and the plan gate sees no extents, so the rule is checked where the extents are known.

**Breaking — old behaviour.** `oracle::evaluate` on a window op used to return the monoid identity (`0` for `Sum`/`Mean`, the identity for `Max`/`Min`, `0` for a `Mean` with a zero valid-tap count) for a window with no in-bounds tap. It now **panics** with `oracle: Window output N has no in-bounds tap (...)` (the oracle has no error channel; its other precondition failures panic too). Adopters whose differential tests feed such a shape, and rely on the identity result, must stop producing the shape. New: `unpopped::window_taps::{window_out_extent, check_window_taps, WindowNoRealTap}` (KISS extent formula and the typed check), `kernel_lift::lift_window_opdef_for_extents` (declines with the new `LiftDecline::WindowWithoutRealTap`), and the extent-free `lift_window_opdef` is unchanged. Tests: `tests/window_without_real_tap_declines.rs` (the KISS control; an enumeration over 4,000-odd geometries proving the helper and showing geometries that pass the span assert and are still declined; the oracle panics on the control and still evaluates a legal window; two seeded mutants, one per call site, each go red).

## `0.38.6` — E1d-4: the launched reduction takes several reduced axes, no kept axis and a fused post (additive); C7 Q5 recorded

`lift_reduction_opdef_launched` no longer declines (1) a reduction over **several reduced axes**: thread `t` takes the indices `t, t+B, ...` of the outermost reduced axis and folds everything under each in row-major order, `Mean` divides by the product of the extents; (2) a reduction with **no kept axis** (one output): block 0 does the row, other blocks idle (`if BlockIdx == 0`); (3) a **fused post**: thread 0 rounds the finalised fold once and the post reads it, as the serial lift does. Order-independent folds equal the serial kernel's bytes; a float `Sum`/`Mean` equals the written order; at `block = 1` every post equals the serial bytes. The declines that remain: a float `Prod` and an integer `Mean`. Tests: `tests/kernel_parallel_reduction_forms.rs`; the old "rank-1 declines" assertion in `kernel_parallel_reduction_agrees.rs` is removed.

**C7 Q5 ruled** (the Unpopped lane's user answered "Go with option C." in session 2026-10-31; reported by the lane, unverified by the PM): the normative rule is that every output window has at least one tap on a real input element; KISS-OPS-6.13-0010/-0011 (board 345 "B") adds that a reader MUST decline any axis where a window has no in-bounds tap. `2*pad <= dilation*(size-1) + 1` is NOT sufficient at dilation > 1 (n=1, k=2, d=2, s=1, p=1 passes it; this entry first said it was sufficient, which was wrong). Recorded in `ROADMAP.md` C7 and `docs/normative-seams.md` section 7.


## `0.38.5` — E1d-3: `lift_row_reduce_opdef_launched`, a block-tree `Access::RowReduce` (additive)

New `kernel_lift::lift_row_reduce_opdef_launched(op, dtype, rank, block, grid)`: one block per row (blocks stride over the outermost leading axis), each stage a block-tree reduction whose single rounded result thread 0 stores in `Shared` and a `Barrier` broadcasts to every thread as `Reduced(s)`, then the epilogue runs over the row's columns strided by thread. Float only (`F32`/`F64`), `rank >= 2`; a rank-1 row reduction, a `Prod` or empty stage list, a non-power-of-two `block` and a zero `grid` decline with a typed `LiftDecline`. `Max`/`Min` stages are order-independent and equal the serial lift's bytes; a `Sum`/`Mean` stage meets the E1d-2 bound and its written order (`docs/e1d-parallel-mapping.md`, "E1d-3 as built"); at `block = 1` the whole kernel equals `lift_row_reduce_opdef`'s bytes. The block-tree fold (`Fold`: publish, log-step rounds, partner `have`) is now one helper in `kernel_lift/block_reduce.rs` shared by both launched lifts; `lift_reduction_opdef_launched` is unchanged in behaviour. Tests: `tests/kernel_parallel_row_reduce_agrees.rs` (Max/Min bit-exact; the Sum/Mean bound and written order; a two-stage centred quotient bit-exact to the written order; softmax and RMS norm within 4 ulps of the serial lift; reproducible and grid-independent; the declines; a dropped round, an unstrided slice and a missing broadcast `Barrier` each seen).

## `0.38.4` — E1d-2: a launched reduction accepts a float `Sum`/`Mean` with a declared bound (additive)

`lift_reduction_opdef_launched` no longer declines a float `Sum` or `Mean`. PM ruling 2026-10-31: allowed with a declared bound, `|result - exact| <= gamma_(n-1) * sum|x_i|` (`u = 2^-53`, plus the final rounding's half ulp for `F32`; against the serial kernel, twice that), and reproducible run to run for a fixed `(grid, block)`. The order is written in `docs/e1d-parallel-mapping.md` ("E1d-2 as built"): thread `t` folds `t, t+B, t+2B, ...` ascending into an `f64`, then `acc[t] = acc[t] + acc[t+s]` for `s = B/2 ... 1`, one rounding at the end; at `B = 1` it is the serial order. Float `Prod` and integer `Mean` still decline (`LiftDecline::UnsupportedForm`, message reworded). Tests: `tests/kernel_parallel_reduction_float_sum_bound.rs` (the bound over five rows including a cancelling one; run-to-run and grid independence; the kernel's bytes equal a plain-Rust reimplementation of the written order; a dropped round and an unstrided slice are seen). The old decline test is renamed `a_form_with_neither_order_independence_nor_a_bound_declines` and now uses a float `Prod`.

## `0.38.3` — integer division and shifts are total at the kernel layer (additive)

PM ruling 2026-10-31 on `docs/int-div-shift-semantics.md`, as recommended. In the kernel interpreter (`run_kernel`) and the cpu-c *kernel* emitter (`CpuC::lower_kernel`), for `I32`/`I64`/`U32`/`U64`: `a / 0` gives `a`; signed `MIN / -1` gives `MIN`; otherwise the quotient truncated toward zero; a shift count is read as unsigned bits modulo the promoted width (64 for 64-bit types, 32 for every narrower one, `S8`/`U8` included: unchanged promote-then-truncate); `<<` is defined for a negative or overflowing left operand and `>>` is arithmetic on signed types, logical on unsigned. Before, the interpreter declined these (`Unsupported`) and the emitter declined them. Integer remainder is the guarded form over the total `Div` (`b == 0` gives `0`; `MIN % -1` is `0` by the wrap), pinned in the tests. Not changed: the intent-layer plan gate still refuses integer `Div` and the `Shl`/`Shr` caller contract stands on the plan path until each emitter adopts the guards (ROADMAP E16). Tests: `crates/unpopped/tests/kernel_int_div_shift_semantics.rs` (interpreter against host-native integers, four seeded mutants red) and `crates/unpopped-cpu-c/tests/kernel_emit_int_div_shift_agrees.rs` (compiled C against the interpreter on the ruled vectors; three seeded mutants of the emitted source red, with an unmutated control).

**Fix found on the way.** Releases 0.37.1 through 0.38.1 were published with four raw NUL bytes in `crates/unpopped/src/contract.rs` (the `revision_hash_of` byte-string literal and its doc comment) and two in this file (behaviour identical, they compiled; no release is yanked): a backslash-zero escape typed through a tool that interprets it. It compiled and meant the same value, which is why nothing caught it; they are now the two-character escape. New guard `crates/unpopped-conformance/tests/no_text_file_contains_a_nul_byte.rs` fails on a NUL in any text file of `crates/`, `docs/`, `.github/` and the root (population control; seen red on an injected NUL).


## `0.38.2` — docs: ROADMAP C7 records CireSnave's rulings on the KISS seam questions

The five questions of ROADMAP row C7 (move versus compute, backend dtypes, vector width, accuracy, window overlap) are ruled by CireSnave (board 338/345, relayed by the PM 2026-10-31); the row now states each ruling and that Q5's exact wording is pending board 345. No code change.

## `0.38.1` — `cfamily::strided_offset_expr` and `cfamily::unravel_decomp`: the strided spellings emitters re-spelled (additive)

Two emitters each kept a private copy of the strided element-offset expression (`baracuda-cuda-emit`'s `offset_expr`/`offset_expr_coord`, `openclownfish-clc`'s `offset_expr`; openclownfish#15), and `baracuda-cuda-emit` the row-major unravel (`emit_unravel_decomp`). They are now one spelling in `unpopped::cfamily`: `strided_offset_expr(bcast, coord, stride, rank, perm)` (`c{d}*{stride}_{si}` per non-broadcast axis, `perm` for a `View::Permute` read, `0` when every axis broadcasts) and `unravel_decomp(axes, indent, lin, ctype, coord, shape, guard)` (the target's wide integer is a parameter: `long long` for CUDA C, `long` for OpenCL C). The format strings are those of the private copies, so switching changes no generated byte; each emitter's own tests are the check when it does. Tests: `tests/cfamily_strided_spelling.rs` (golden strings; three seeded mutants, dropping the broadcast filter, ignoring `perm`, dropping the divide, each go red).

## `0.38.0` — BREAKING: `ArtifactKind` and `SynthKernel` are `#[non_exhaustive]`; `HipCodeObject` and `SpirV` added

`jit::ArtifactKind` gains `HipCodeObject` (ELF code-object bytes: hipRTC / `hipcc --genco`; Rockfish R7d) and `SpirV` (little-endian bytes of the word stream), and both it and `jit::SynthKernel` are now `#[non_exhaustive]`, so a later target is an additive variant. **Migration:** a `match` on `ArtifactKind` needs a wildcard arm (refuse an artifact you do not know, as a loader already refuses `Stub`); build a `SynthKernel` with the new `SynthKernel::new(entry_point, source, artifact, kind)` instead of a struct literal. `Compiler::artifact_kind()` keeps its `Ptx` default; a compiler for another target overrides it. Payloads are unchanged: a compiled artifact is `Vec<u8>` plus a kind; SPIR-V words straight from an emitter ride `GeneratedKernel::with_words` (0.37.1), not `SynthKernel`. No in-tree consumer matched the enum or built a `SynthKernel` literal (the one construction is in `jit.rs`).

## `0.37.1` — `GeneratedKernel` can carry a binary: `with_words` / `words` / `revision_hash` (additive)

`GeneratedKernel::with_words(Vec<u32>)` and `words() -> Option<&[u32]>` let a binary target (Vulkane's SPIR-V emitter is the first) return its compiled word stream beside the source text it was built from; `GeneratedKernel::new` is unchanged, so every existing backend compiles and behaves as before, and `generate`'s provenance stamp keeps the words. New `GeneratedKernel::revision_hash()` is what the contract's `kernel_revision_hash` and the link-registry row now use: FNV-1a over the source, and, when words are present, over a `\0words\0` tag and each word little-endian, so recompiling the same source into different words re-mints the revision. A kernel without words hashes byte for byte as before (pinned against the FNV-1a value for `"a"`). The ABI/binding manifest (ROADMAP E5) is not part of this change. Tests: `tests/generated_kernel_carries_words.rs` and the `contract.rs` hash test.

## `0.37.0` — BREAKING: the core carries no Slang grammar (`parse_slang`, `SLANG`, `tree-sitter-slang` removed)

`unpopped::convert::{parse_slang, SLANG}` and the `tree-sitter-slang` dependency are gone, and the `convert` feature now enables only `tree-sitter` (the shared C-family walkers and the `Frontend` type). The Slang front end is Vulkane's: use `vulkane-slang-parse` 0.17.0 (`vulkane_slang_parse::{SLANG, parse_slang}`) with `lift`, `lift_elementwise`, `lift_reduction`, `lift_scan` here, or build a `Frontend` with `Frontend::new`. CUDA left the same way in 0.30.0 (`baracuda-cuda-parse`). The walkers, `Frontend`, `Frontend::new` and `with_intrinsics` are unchanged. **MSRV claim, as measured:** `unpopped`, `unpopped-vocab` and `unpopped-cpu-c` build on the declared 1.85 (`cargo +1.85 build -p unpopped -p unpopped-vocab -p unpopped-cpu-c`), and `unpopped-vocab` and `unpopped-cpu-c` also test on it; `unpopped`'s own tests run on stable because the dev-dependency `tree-sitter-slang` needs rustc 1.90 (the `msrv` CI job is split accordingly). This crate's own tests and the `slang_corpus_report` example build a Slang `Frontend` from `tree-sitter-slang`, now a dev-dependency only; `tests/neutral_core_names_no_cuda_grammar.rs` guards the shipped manifest and `convert.rs` (its controls prove the shipped/dev split lands where it should).

## `0.36.0` — BREAKING: `unpopped-slang` leaves the workspace (it is Vulkane's, as `vulkane-slang-emit`)

The Slang emitter moved to Vulkane (PM ruling 2026-10-30, CireSnave: *"Vulkane now owns Slang in our ecosystem."*): `vulkane-slang-emit` 0.17.0 is published with the code and its history, and the three conformance cells that spanned both emitters (`cell_token_is_not_a_computation`, `dtype_lowering_coverage`, `lower_kernel_default_is_the_typed_decline`) live in its `tests/`, with `unpopped-cpu-c` as their dev-dependency. This release deletes `crates/unpopped-slang`, its workspace dependency and the conformance crate's dev-dependency. The first two cells keep their `CpuC` halves here (`cell_token_is_not_a_computation`, `lower_kernel_default_is_the_typed_decline`); the dtype matrix, which compared the two emitters, is gone from this repo.

**Breaking for consumers of the line.** `unpopped-slang` ends at 0.35.3 on crates.io (deprecated since 0.34.13, nothing yanked); there is no `unpopped-slang` 0.36. A crate that depends on `unpopped-slang` tracking the `unpopped` line can no longer do so: it must move to `vulkane-slang-emit`. Known consumers, read from each repo's `origin/main`: `baracuda-cuda-emit` (a test-only dev-dependency, `unpopped-slang = "0.35.3"`, used by its cross-backend tests) and `unpopped-harness` (pinned `0.22.0`, unaffected until it bumps). Published `unpopped-slang` versions keep resolving; no `unpopped` API changes in this release (`parse_slang` and the `SLANG` residue stay until the next breaking step).

## `0.35.5` — E1d-1: a block-tree Reduction launched with Shared and Barrier (additive; one behaviour change)

`kernel_lift::lift_reduction_opdef_launched(op, dtype, rank, block, grid)` lifts a single-axis `Access::Reduction` as one cooperating block per output: each thread folds a strided slice of the reduced axis, the partials go through a `Shared` array and a log-step tree with a `Barrier` per round, thread 0 stores, and blocks stride over the outermost kept axis. It takes only order-independent kinds (integer `Sum`/`Prod`/`Max`/`Min`, float `Max`/`Min`), so it is bit-exact against the serial kernel except for NaN payload and the sign of a zero when both zeros occur in a `Max`/`Min`; float `Sum`/`Prod`/`Mean`, integer `Mean`, a fused post, several reduced axes, no kept axis and a non-power-of-two `block` decline with a typed `LiftDecline` (`BadLaunch` for the launch shape). Geometry is the caller's, never derived. Proof: `tests/kernel_parallel_reduction_agrees.rs` (`run_launch` equals the serial kernel over six kinds, three layouts and seven geometries; six broken copies each disagree or trap).

**Behaviour change in the barrier checker.** `check_kernel`'s barrier-uniformity rule treated every `Exec` leaf as thread-divergent, so a `Barrier` inside a loop whose bounds read `BlockIdx`, `BlockDim` or `GridDim` was rejected with `BarrierDivergent`. Those three read the same in every thread of a block, so they are now uniform; `ThreadIdx`, `LaneId`, `SubgroupId` and `SubgroupSize` stay divergent and the four pinned over-rejections are unchanged. The checker only accepts more kernels, never fewer. Pinned by `a_barrier_under_block_level_exec_ids_is_accepted_and_under_thread_ids_is_not` in `tests/kernel_barrier.rs`, which fails on the old rule (the block-strided loop is rejected) and on a rule that makes `ThreadIdx` uniform (the last assertion).

## `0.35.4` — E1d-0: an Elementwise kernel launched with a grid-stride loop (additive)

`kernel_lift::lift_elementwise_opdef_launched(op, dtype, rank, block, grid)` lifts an Elementwise op with its outermost output axis as a grid-stride loop on `grid` blocks of `block` threads along axis 0, and a `LaunchShape` to match; `LiftDecline::BadLaunch` (new variant of a `#[non_exhaustive]` enum) refuses a zero `block` or `grid`. The geometry is the caller's, never derived from an extent, and the parallel axis is declared by the lift from the op family, not found by inspecting loops (`docs/e1d-parallel-mapping.md`). The kernel interpreter's integer evaluator now accepts a wrapping integer-to-integer `Cast` (the U32 execution ids become the I32 counter); a saturating one still refuses. Proof: `run_launch` equals `run_kernel` byte for byte across grids 1/3/7 and blocks 1 to 256 over three ops with special values, and four seeded mutants (drop the stride, drop the block factor of the start, drop the cast wrap, accept any saturation) each go red. A new conformance test fails the build if any `crates/*/src` file contains a launch spelling.

## `0.35.3` — `Frontend` carries its own math-call tables

**Additive; no breaking change.** `Frontend` gains `unary_fn` and `binary_fn` (function pointers from a source-language math-call name to the IR op), defaulting in `Frontend::new` to the CUDA spellings it has always recognised, and a const `Frontend::with_intrinsics(unary, binary)` to override them. A language that overloads the math names (OpenCL C `exp`/`sqrt`/`pow`) can now lift them; asked for by openclownfish. `Frontend` is `#[non_exhaustive]` and `new` keeps its six arguments, so no caller changes. First slice of ROADMAP I1; the CUDA default tables stay in core until `baracuda-cuda-parse` supplies its own. The `parse` docs now say the shared walkers need a `tree-sitter-cpp`-shaped grammar (`indices` field).

## `0.35.2` — docs: E1d parallel mapping design note

**Docs only; no code, no API, no behaviour change.**

## `0.35.1` — docs: integer division, remainder and shift semantics, measured per target (design note)

**Docs only; no code, no API, no behaviour change.** `docs/int-div-shift-semantics.md` records what C11, the C++ draft, PTX ISA 9.4, LLVM, OpenCL C 3.0, GLSL 4.60.8, SPIR-V and WGSL each specify for integer division by zero, `MIN / -1` and a shift count at or above the width, with sections cited, and recommends one total IR rule (WGSL's division cases, shift count modulo the width). Awaiting the PM's ruling; integer `Div` stays rejected and `Shl`/`Shr` keep their caller contract until then.

## `0.35.0` — BREAKING: `tree-sitter` 0.26 → 0.27 (the `convert` feature)

`Frontend::parse` returns a `tree_sitter::Tree`, so the grammar-runtime version is part of this crate's public API: every external `Frontend` (Baracuda's CUDA frontend, openclownfish, `vulkane-slang-parse`) must build its `Tree` with `tree-sitter` 0.27 to link against this release. No `unpopped` source changed; `tree-sitter-slang` 0.3.1 (already the latest) builds against 0.27. CireSnave's standing rule is every dependency on its latest version. `cargo test --workspace --all-features` (129 test results, 0 failed) and `clippy --workspace --all-targets --all-features -D warnings` pass.

## `0.34.13` — `unpopped-slang` is deprecated: the final release

**Docs and metadata only; no code, no API, no behaviour change.** `unpopped-slang` carries a crate-doc notice, a "DEPRECATED" description and the crates.io `deprecated` maintenance badge, all pointing to `vulkane-slang-emit` (Vulkane owns Slang, CireSnave 2026-10-30; handover `vulkane` `docs/design/slang-parser-emitter-handover.md`, vulkane#107). Only `unpopped-slang` is published at this version; the other crates stay at their published versions. The crate is removed from the tree in the next PR.

## `0.34.12` — docs: ownership map records Slang as Vulkane's

**Docs only; no code, no API, no behaviour change.** `docs/parser-emitter-ownership-map.md` sections 1 and 9 now say Vulkane owns Slang (CireSnave 2026-10-30), with the handover in `vulkane` `docs/design/slang-parser-emitter-handover.md` (vulkane#107). `unpopped-slang` is untouched and stays in-tree until `vulkane-slang-emit` is published.

## `0.34.11` — docs: ROADMAP E10 closed as not checkable in `validate_row_sort`; E1c and E2 move to Vulkane

**Docs only; no code, no API, no behaviour change.** `k <= 1024` is the contract of the out-of-tree CUDA bitonic variant (the base rank sort has no limit), and `validate_row_sort` runs on a `StructureKey` with no numeric extents, so it cannot check it. ROADMAP owner column for E1c and E2 is now Vulkane (PM ruling 2026-10-30).

## `0.34.10` — feat: the cpu_c kernel emitter spells integer compute (`I32`, `I64`, `U32`, `U64`) (E1b-int)

**Behaviour change in `CpuC::lower_kernel` only; no API change.** A `KernelFn` whose compute dtype is `I32`, `I64`, `U32` or `U64` was `LowerError::UnsupportedKernel` and is now emitted as serial C; every other dtype (16-bit, narrow, packed) is still that typed decline. In the integer forms, `+ - *` wrap in two's complement through the unsigned type (C's signed overflow is undefined), `Select` tests its condition against zero and moves the arm, `Max`/`Min` and the comparisons yield the integer 1/0, and `& | ^` are the C operators. Integer `/`, shifts and the logical operators decline with a typed reason (the oracle's rules for a zero divisor and an oversized shift are not ones the emitter has been taught).

`unpopped-cpu-c/tests/kernel_emit_int_reduce_agrees.rs` (reductions over both axes, scans in both directions and exclusivities, a scan pre-map, 1-D windows with padding, stride and dilation) and `kernel_emit_int_scatter_agrees.rs` (gather with `Skip`/`Clamp`/`ZeroFill`, scatter with `Assign`/`AtomicAdd`/`AtomicMax`/`AtomicMin`, `bincount` at both index widths) compile and run lifted kernels and compare output bytes with `run_kernel`: bit-exact. The corpus wraps (`MAX + 1`, a product past the width), has an all-negative `Max` row and an all-positive `Min` row, and a destination that starts non-zero.

Seeded mutants on the emitted C, all caught: a `Max` turned into a `Min`, the `Max` first-element rule removed (the accumulator then stays 0 on an all-negative row), the wrapping add narrowed to 16 bits, the scatter's negative-index and one-past-the-end tests off by one, an `AtomicMax` that kept the smaller, and a `bincount` that added 2. (A first narrowing mutant on one row was equivalent, the row cancels under truncation; it is judged on a row that does not.) `integer_compute_is_a_typed_decline` is replaced by `unsupported_integer_widths_are_still_a_typed_decline`, which pins the 16-bit refusal. Test harness: `kernel_run.rs` binds `U64`, and `kernel_data.rs` builds 8-byte `I64`/`U64` elements (a zeroed `I64` buffer had been half its size).

The serial loop is a correctness reference, not a performance or device-timing claim (PM ruling 2026-10-30).

## `0.34.9` — test: cpu_c kernel emitter agrees with the interpreter on Gather, Scatter and Im2Col (E1b, part 4; E1b complete for float kernels)

**Tests and docs only; no API or behaviour change.** `unpopped-cpu-c/tests/kernel_emit_gather_scatter_agrees.rs` and `kernel_emit_im2col_agrees.rs` compile and run lifted kernels and compare output bytes with `run_kernel` (bit-exact except NaN sign/payload). Gather: `Skip`, `Clamp` and `ZeroFill` with `I32`, `I64` and `U32` index buffers, both axes, a broadcast 1-D index and `F64`. Scatter: `Assign` and `AtomicAdd` with the same index types, both axes, `index_add` and `F64`. Im2Col: padding, stride, dilation, batch and channels, a rectangular input and window, `F64`. The output starts non-zero (`7.0`), so `Skip` is distinguishable from `ZeroFill` and an unwritten cell shows; the index corpus holds negatives, the last valid row, one past it, far-out values and each index type's extremes. The emitter needed no change.

Seeded mutants on the emitted C, all caught: the gather and scatter negative-index and one-past-the-end tests off by one, the clamp's lower branch inverted, a scatter-add turned into an assign, and, for Im2Col, the clamp's upper limit one too high (row and column), the tap test inverted (row and column) and the pad value changed from the typed zero. (Two mutants I first tried, `>` to `>=` in a clamp at zero, were equivalent and are not kept.)

**Not emitted yet, and pinned:** an integer compute dtype (`Scatter`/`Gather` over `I32`/`I64` data, `Bincount`, `AtomicMax`/`AtomicMin` on integers, integer reductions and scans) is `LowerError::UnsupportedKernel` from `admit` (`integer_compute_is_a_typed_decline`); that is the next emitter change, not a test gap.

Harness correction: `same_bytes` judged every output buffer by the kernel's compute dtype, so an `I32` index buffer written by an `F32` kernel (RowSort's) was compared as `f32` with NaNs canonicalised. It now takes each buffer's own dtype; `nan_is_equal_only_to_nan` gains the control that two integers that are both NaN as `f32` still differ. No earlier result changed (the indices there are small, so never NaN as `f32`). `tests/support/kernel_run.rs` also binds `I64` and `U32` buffers.

Also recorded (docs): the 2026-10-30 parser/emitter ownership assignments (SPIR-V, GLSL, HLSL, WGSL to Vulkane; HIP C++ to Rockfish; SYCL/DPC++ to Bonefish; Metal and Slang owners open) in `docs/parser-emitter-ownership-map.md` section 9, which supersedes that map's earlier "Vulkane is not a stakeholder" finding.

The serial loop is a correctness reference, not a performance or device-timing claim (PM ruling 2026-10-30).

## `0.34.8` — test: cpu_c kernel emitter agrees with the interpreter on RowReduce and RowSort (E1b, part 3)

**Tests and docs only; no API or behaviour change.** `unpopped-cpu-c/tests/kernel_emit_row_reduce_agrees.rs` and `kernel_emit_row_sort_agrees.rs` compile and run lifted `Access::RowReduce` and `Access::RowSort` kernels and compare output bytes with `run_kernel`. RowReduce: the four identity epilogues, an all-negative `Max` and all-positive `Min` row, NaN/infinity rows, and softmax, a centred quotient and an RMS norm (`F32` within 3 ulps, tolerance mode; `F64` exact). RowSort: every `SortOut`, full and capped (`k_out` 1, 3, 11), both directions, `F32`/`F64`, rank 2 and 3, over a corpus of ties, both zeros, infinities and NaNs of several signs and payloads; values are bit-exact except NaN sign/payload, indices exact. The emitter needed no change.

Seeded mutants, all caught, on the emitted C: the stage accumulator declared `float` (sum 3.5 becomes 2.5); a float stage accumulator under softmax tolerance mode leaves the 3-ulp bound (row `[0, -18.42 x 100]`, so the tolerance is not vacuous); the sort comparator with its two tie-breaks (`<=` and `<`) swapped and with its NaN test inverted each change the output bytes.

The serial loop is a correctness reference, not a performance or device-timing claim (PM ruling 2026-10-30). Not here: Im2Col, Gather, Scatter (E1b, next PR).

## `0.34.7` — test: cpu_c kernel emitter agrees with the interpreter on Contraction and Window (E1b, part 2)

**Tests and docs only; no API or behaviour change.** `unpopped-cpu-c/tests/kernel_emit_contraction_window_agrees.rs` compiles and runs lifted matmul (`F32`/`F64`, dense and column-major operands) and batched matmul kernels, and 1-D `Sum`/`Max`/`Min`/`Mean` windows (padded and strided, both `Mean` divisors, dilation, `F32`/`F64`), comparing output bytes with `run_kernel` (bit-exact except NaN sign/payload, below). The emitter needed no change. The two `Mean` divisors are shown to give different bytes, so one divisor for both could not pass.

Seeded mutants, both caught: the contraction accumulator declared `float` (3.5 becomes 2.5) and the window accumulator declared `float` (1 becomes 0), made on the emitted C.

One harness correction: a NaN made by an operation (`inf - inf`, `0 * inf`) has the host's sign (x86: negative) where the interpreter makes the positive one. The exact comparison is therefore **bit-exact except NaN sign/payload**: any two NaNs are equal (`canonical_nans` in `tests/support/kernel_run.rs`), which is not semantic here because the spec treats NaN as one value and no op reads a NaN's sign or payload. Every non-NaN byte (including `-0.0` vs `0.0` and the infinities) is still compared exactly, and `nan_is_equal_only_to_nan` proves NaN vs a number, `+inf` vs NaN and finite vs NaN still fail. Earlier E1a/E1b tests never produced such a NaN, so none changed result.

The serial loop is a correctness reference, not a performance or device-timing claim (PM ruling 2026-10-30). Not here: RowReduce, RowSort, Im2Col, Gather, Scatter.

## `0.34.6` — test: cpu_c kernel emitter agrees with the interpreter on Reduction and Scan (E1b, part 1)

**Tests and docs only; no API or behaviour change.** `unpopped-cpu-c/tests/kernel_emit_reduce_agrees.rs` lowers lifted `Access::Reduction` and `Access::Scan` kernels (`lift_reduction_opdef`, `lift_scan_opdef`) with `CpuC::lower_kernel`, compiles the C, runs it and compares output bytes with `run_kernel` (bit-exact except NaN sign/payload since 0.34.7; before it, byte-exact): every `ReduceOp` over the last axis and over the outer axis with `keepdim`, every scan monoid forward-inclusive and reverse-exclusive, `F32` and `F64`. The corpus holds NaN (first and mid-row), signed zeros, infinities, an all-negative row and a row that cancels in `f32` but not in `f64`. Fused posts (tolerance mode) agree within 3 ulps for `F32` and byte-exact for `F64`. The emitter needed no change: the E1a statement spelling already covers these kernels.

Seeded mutants, each caught: the generated accumulator declared `float` instead of `double` (reduction row 0 gives `-0.5` not `0.5`), the scan prefix declared `float` (element 2 gives `0` not `1`), and the same prefix mutant under a fused post, which leaves the 3-ulp bound (so the tolerance is not vacuous). The kernel checker rejects an `F32` accumulator, so these mutate the emitted source; `tests/support/kernel_run.rs` gains `run_c_mutated` for that.

The serial loop is a correctness reference, not a performance or device-timing claim (PM ruling 2026-10-30). Not here: Contraction, Window, RowReduce, RowSort, Im2Col, Gather, Scatter (E1b, next PRs).

## `0.34.5` — feat: `Backend::lower_kernel` and the cpu_c serial-C kernel emitter (E1a)

**Additive.** `Backend::lower_kernel(&KernelFn)` is a new **defaulted** trait method (PM ruling 2026-10-30), so every existing backend, Baracuda's and Fuel's included, compiles unchanged; the default returns the new typed decline `LowerError::UnsupportedKernel` (not `UnsupportedOp`, never a panic). `Lowering` gains a `local` seam and `local_types`, so a typed node over a kernel `Local` can be spelled and typed.

`unpopped-cpu-c` overrides it: a `KernelFn` becomes **serial C**, one logical thread, returning `0`, `1` (out of bounds) or `2` (zero loop step), which are the interpreter's traps. Coverage in E1a: `F32`/`F64` compute, buffers and scalars the C type table spells, no launch, allocation, barrier or packed local; anything else is `UnsupportedKernel`. Constants are cast to the compute type so an `f32` expression rounds per operation like `float`, not once at double.

**This is a correctness reference. The serial loop is not a performance claim and no 4070 or other device timing follows from it** (PM ruling 2026-10-30; the parallel mapping is stage E1d, its own note and ruling).

Tests: `unpopped-cpu-c/tests/kernel_emit_agrees.rs` compiles the emitted C with the host compiler and compares output bytes with `run_kernel` (F64 byte-exact, since 0.34.7 bit-exact except NaN sign/payload; F32 compound expressions within 3 ulps, the spec's tolerance mode, plus an exact per-operation check in Rust that the interpreter cannot make), with 12 seeded mutants all caught; `unpopped-conformance/tests/lower_kernel_default_is_the_typed_decline.rs` pins the default for `Slang`, a bare backend and an overriding backend, with five sabotages (panic, `Ok`, `UnsupportedOp`, empty and unattributed reason) all caught. The host-compiler driver moved verbatim to `tests/support/cc.rs`. Also fixed: cpu_c's module docs said unsupported schedules "panic"; they return `UnsupportedSchedule`.

Not here (E1b onward): Reduction, Scan, Contraction, Window, RowReduce, RowSort, Im2Col, Gather, Scatter through this path; Slang; a `ResourceMap` parameter (Slang needs one; cpu_c's argument layout is fixed and documented in `kernel.rs`, so the E1 note's `bindings` parameter is deferred to the Slang stage).

## `0.34.4` — docs: E1 design note, reference emitters beyond `Schedule::Scalar`

**Docs only; no code, API or behaviour change.** `docs/e1-emit-from-the-kernel-layer.md` frames ROADMAP row E1: the options (grow `Backend::lower` per schedule, emit from a lifted `KernelFn`, or stop), a recommendation (emit from `KernelFn`, staged cpu-c first, differential against `run_kernel`), the trait shape and argument ABI it needs, and four decisions for the PM. Also records that cpu-c's module docs say "panics" where the emitter returns a typed `UnsupportedSchedule` decline.

## `0.34.3` — docs: review records

Documentation only; no code change.

## `0.34.2` — feat: `Barrier` in `run_launch`, the resumable evaluator and barrier-aware data races (U3 row 4, PR 3)

**Additive.** `run_launch` now runs kernels with `Stmt::Barrier`. Each thread of a block is a resumable evaluation (an explicit frame stack, `oracle::kernel_resume`, because a barrier can sit inside a loop); a phase runs every runnable thread until it reaches a barrier or finishes, and when every thread of the barrier's scope (the block, or the subgroup) waits at the same barrier statement they all advance. `KernelTrap::BarrierMismatch` (new): a thread finished while peers waited for it (a `Return` before a barrier, which the checker allows), or the threads of a scope waited at different barriers and none could be released.

**`DataRace` is now barrier-aware.** Every access carries who made it and how many barriers had released around it. Two accesses to one element, one of them a write, conflict unless ordered: same thread, or the same block with a block barrier between them, or the same subgroup with a subgroup or block barrier between them. Accesses by different blocks are never ordered. Readers are tracked until the next write, so the write-after-read hazard (a fast thread's next-round store against a slow thread's read of the last round) is caught.

`run_kernel` and the lifting differential keep the recursive evaluator (design note section 5). The resumable one is a second implementation of loop semantics, so `tests/kernel_resume_agrees.rs` runs nested loops with `Break`, `Continue`, an early `Return` and a `While` through both and compares the output over six inputs that reach different branches.

Tests: `tests/kernel_barriers_run.rs` (tile reverse, barriers in a loop with and without the second barrier, subgroup versus block scope, global ordering inside and across blocks, mismatch by `Return` at both scopes), `tests/kernel_resume_agrees.rs`, and unit tests on `release` for the guards a checked kernel cannot reach. Every new rule was mutated in the source: 33 mutants, each turned a named test red; seven survived the first round (a readers-by-thread-index bug, a missing zero-step test, and the `release` guards that no checked kernel can fire), and each now has a test that kills it.

**With this row 4 is complete:** ids, launch shape, shared/private arrays, barriers with a uniformity rule, and a driver that runs them. Not here: `Constant` initializers, atomics, cluster scope, pointer values (design note section 8).

## `0.34.1` — feat: `run_launch`, the per-thread driver for barrier-free kernels (U3 row 4, PR 2)

**Additive.** `oracle::kernel_launch::{run_launch, run_launch_with_subgroup}` run every thread of a launched kernel, block by block (x fastest), threads one after another. `Exec` ids evaluate (`ThreadIdx`, `BlockIdx`, `BlockDim`, `GridDim`, `LaneId`, `SubgroupId`, `SubgroupSize`); the subgroup size is the launch range's minimum unless the caller passes one inside the range. `Shared` (per block) and `Private` (per thread) allocations are real storage, sized by `Static` or by the integer argument a `Param` extent names.

`KernelTrap` (already `#[non_exhaustive]`) gains `AllocOutOfBounds`, `UninitializedShared`, `UninitializedPrivate` and `DataRace`. **Shared memory is not zero-filled**: a read of an element no thread stored traps, so a missing barrier cannot hide behind a zero. **`DataRace`**: two threads touching one element with at least one write, for global buffers across the whole launch and for shared memory within a block. That covers the store/store case and a read of another thread's store; sequential execution would otherwise let the order the threads happen to run in satisfy it. v0's "later store wins" was sound for one thread only.

Declined by name, not guessed: a `Barrier` statement (PR 3), reading a `Constant` allocation (`AllocDecl` has no initializer), and anything `run_kernel` already declines. `run_kernel` still runs only unlaunched kernels and now says to use `run_launch` for the others. `run_launch` on an unlaunched kernel is `ArgMismatch`.

Tests: `tests/kernel_launch.rs`; each trap has a program that raises it and its nearest legal variant. 16 source mutants of the driver each turned a named test red; two survived at first (a "several readers" bit that cannot fire without barriers, now removed with a note for PR 3, and a shared-read race test that accepted either of two traps, now exact).

## `0.34.0` — feat (BREAKING): execution ids, launch shape, memory-space allocations and `Barrier` in the kernel layer (U3 row 4, PR 1: types and checker)

**Breaking:** `ir::ScalarExpr` and `ir::DagNode`/`DagKey` gain one variant, `Exec(exec::ExecId)` (decision D-R4-1: one leaf, a `#[non_exhaustive]` payload), and `kernel::Stmt` gains `Barrier { scope }`. Every exhaustive `match` on them needs an arm (inside this workspace: `backend`, `cfamily`, `contract`, `jit`, `optimize`, `oracle`, `pattern`, `plan`, `recipe`, `types`, `kernel_lift`, `unpopped-slang`). An `Exec` leaf is opaque like `Local`: never an `Input`, never folded, typed `U32` (D-R4-2), refused by the plan gate (`types::has_local` now covers it), declined by every `Backend` with a typed decline, and declined by the OpDef lifts (`UnsupportedLeaf("Exec")`).

**Additive:** new module `exec` (`Scope`, `ExecId`, `LaunchShape`, `SubgroupSize`, `MemorySpace`, `Extent`, `AllocDecl`); `KernelFn::{launch, allocs}` (both `#[serde(default)]`; `KernelFn::new` sets them empty, so every existing producer is unchanged) with `with_launch`/`with_allocs`; `kernel::Place::Alloc { alloc, index }` (arrays by id, no pointer values: D-R4-3); eleven `KernelError` variants (`ExecWithoutLaunch`, `ExecAxisOutOfRange`, `BadLaunch`, `SubgroupIdWithoutSubgroup`, `AllocSpace`, `AllocExtent`, `WriteToConstant`, `SharedWithoutLaunch`, `BadBarrierScope`, `BarrierDivergent`; a `Barrier` in an unlaunched kernel is `ExecWithoutLaunch`). `check_kernel` moved to a private `kernel_check` module and is re-exported from `kernel` unchanged.

**D-R4-5 over-rejects, on purpose.** `BarrierDivergent` is a conservative taint rule (every `Exec` read and every global, shared or private load is divergent; control and loop-carried flow are followed to a fixed point). It never accepts a divergent barrier and refuses some uniform programs; the four the design note names are pinned in `tests/kernel_barrier.rs` as `rejected_1..4`, so a relaxation is a deliberate test flip.

**Not run yet.** The interpreter traps `KernelTrap::Unsupported` (by name) on a kernel with a launch or allocations; `run_launch` is PR 2 and 3 of the row. A kernel can *check* and not *run* for now.

**Migration note for the two consumers:** re-vendor for the two new variants; the leaf list is `ScalarExpr::Exec(ExecId)`, `DagNode::Exec`, `Stmt::Barrier`, `Place::Alloc`, `KernelFn.launch/allocs`. No change to `ElementKind`, `OperandDesc`, `ArchSku`, `Frontend` or `Backend`.

Tests: `tests/kernel_exec.rs` (every checker rule with a one-change mutation and a control) and `tests/kernel_barrier.rs`; each rule was also mutated in the source and caught.

## `0.33.1` — docs: U3 row 4 design note, execution scopes and memory spaces

`docs/u3-row4-scopes-and-memory-spaces.md`: one `ScalarExpr::Exec` leaf, `LaunchShape`, `Place::Alloc` arrays (no pointer values), `Stmt::Barrier` with a conservative uniformity rule, and the per-thread driver, as one breaking increment (0.33.0). Design only; no code. The barrier-uniformity check (D-R4-5) is conservative and will reject some correct programs; the cases are listed in the note for a later relaxation row.

`SECURITY.md` added with the supported-versions text: the latest line gets security fixes, an older line only when the backport is small, no period promised. Lines 0.25.x-0.32.x are not supported by default under it.

## `0.33.0` — feat (BREAKING): `Frontend` is `#[non_exhaustive]`; the declared `ResourceMap` and the `lift_*_with` entry points (U3 row 3, #113)

**Breaking:** `convert::Frontend` is now `#[non_exhaustive]`, so a struct literal no longer compiles outside this crate. Build one with the new `const fn Frontend::new(name, kernel_marker, residue, out_name, in_prefix, parse)` (today's six fields, in order); `SLANG` is unchanged. **Migration:** Baracuda's `baracuda-cuda-parse` `CUDA` const (`Frontend { .. }` at `lib.rs:72`) becomes one `Frontend::new(..)` call. Fuel builds no `Frontend` (a grep of `fuel/crates` finds none).

**Additive:** `resource_map::{ResourceMap, DeclaredBuffer, ResourceMapError}`; `convert::{lift_elementwise_with, lift_reduction_with, lift_scan_with, lift_with}` taking `Option<&ResourceMap>` (the four existing `lift_*` keep their signatures and call them with `None`); `LiftProvenance { Declared, Inferred }`; `LiftError::{UndeclaredResource, BadResourceMap}` (`LiftError` was already `#[non_exhaustive]`, both map to `UnrecognizedButExpressible`). With a map, the output is the one `Write`/`ReadWrite` buffer, operand `K` is the `K`th `Read` buffer in declaration order whatever the source calls it, and a declared `Params` field is `ScalarExpr::Param(K)`; a name the map does not declare is `UndeclaredResource`, never a fallback to inference. `Lifted` gains `provenance` and `resources` and becomes `#[non_exhaustive]` (a grep of `baracuda/crates` for `Lifted {` finds no consumer literal).

**Migration note for the two consumers (PM requirement c):** no change to `ElementKind`, `OperandDesc`, `ArchSku` or `ScalarExpr` (`git diff 4b5bedc -- crates/unpopped/src/ir.rs crates/unpopped-vocab/src` is empty), so Fuel's contact is untouched and Baracuda needs no new `ScalarExpr` arm or typed decline from this row; row 4 carries the new leaves. No array members exist in Fuel's measured corpus (147 kernels, 635 `Params` fields, none array, vector or nested), so std140 and scalar layout agree today; `ParamField` cannot represent one, a limit stated for future corpora. Tests: `tests/resource_map_lift.rs` (9). Mutation-checked, each killed by named tests: operand index reversed (3 tests), provenance hard-coded `Declared` (2), the undeclared-name branch replaced by fallback (2), `ResourceMap::check` skipped (1); `position` to `rposition` is an equivalent mutant (names are unique) and was replaced by the reversal. Proposed number; the PM allocates (0.33.0 first of the 0.33.x release, row 4 follows as 0.33.1).


## `0.32.27` — docs: the U3 row 3 design note, the resource map and the `Frontend` change (#113)

`docs/u3-row3-resource-map-and-frontend.md`, docs only, no code: `Frontend` goes `#[non_exhaustive]` with a `const fn new`; a per-call `ResourceMap` (buffers plus a `Params` layout whose `LayoutRule` has no default) enters through `*_with` siblings of the four `lift_*` entry points, which keep their signatures; `Lifted` records `Declared` or `Inferred`; the layout rule is data in the map, not a `Frontend` field. Names no change to `ElementKind`, `OperandDesc`, `ArchSku` or `ScalarExpr`. The PM's rulings on its open questions are in its section 6. Proposed number; the PM allocates.

## `0.32.25` — test: runtime base offsets on the gather and scatter lifts (U2, #113)

`tests/kernel_gather_scatter_offset_agrees.rs`: a gather and a scatter-add with `BaseOffset::Runtime` on every operand agree with the oracle on offset, junk-padded buffers, leave the padding untouched, and disagree once any one input's offset is dropped. Test and docs only; no lift change (the offset is the argument buffer's `base_offset`, so the lifted kernels were already offset-free).

## `0.32.24` — feat (additive): `bincount` lifts (U2, #113)

`lift_scatter_opdef` now lifts `OpDef::bincount`, the one scatter whose output dtype is not its compute dtype: one integer input that is also its own index, a constant body, and an `I32` count destination, lifted as `out[x[i]] += ConstInt(c)` at the count dtype (`tests/kernel_bincount_agrees.rs`, 3: `I32` and `I64` data against the oracle, the in-range total and the unhit bin as controls, and the declines). Any other per-output dtype declines (`"a per-output dtype that is not a count"`: a non-integer constant, a non-add combine, a float count). Writing the test found the oracle bug fixed in 0.32.20 (`bincount` counted only the first `bins` elements of its input). Mutation-checked, each killed by a named test: the increment off by one, the add-only guard removed, the destination local typed as the compute dtype, and the count path bypassed. No trait or struct shape change.

## `0.32.23` — feat (additive): `lift_scatter_opdef`, the scatter lift (U2, #113)

`lift_scatter_opdef` lifts an `Access::Elementwise` op whose output is a `WriteIndex::ScatterIndexed` write (`scatter`, `scatter_add`, `index_add`; `Assign`, `AtomicAdd`, `AtomicMax`, `AtomicMin`; index dtype `I32`/`I64`/`U32`; full-shape and 1-D indexes on axis 0 and 1), byte-identical to the oracle (`tests/kernel_scatter_agrees.rs`). The iteration is the source's; the destination extent along the axis is one more scalar parameter; out-of-range targets are skipped; the atomics are a serial read-modify-write in the oracle's order, so even a duplicate target under `Assign` agrees (last writer, same order). The kernel does not zero the destination (the caller owns the start value; a test adds into a destination holding 100). New `LiftDecline::NotScatter`; a float atomic max/min, a non-`Skip` policy and `bincount` (per-output dtype) decline with a reason. Mutation-checked, each killed by named tests: `CmpGe` to `CmpGt`, `CmpLt` to `CmpLe`, the add combine replaced by a max, the max and min combines swapped, and the destination written at the counters instead of the index. No trait or struct shape change. Proposed number (after #173's 0.32.18); the PM allocates.

## `0.32.22` — feat (additive): `lift_contraction_opdef` accepts views on its factors (U2, #113)

A matmul whose operands carry `View::Permute` (what a planner emits for a transposed factor) now lifts instead of declining. The oracle reads a contraction's factors through the bound operand's own strides and never reads the view, so the view is recognition metadata and the kernel is the view-free one; this is the opposite of the Elementwise lift (#113 views), where `Permute` is lift code, and reordering coordinates here would transpose twice. A view on a fused bias, which the oracle does read, declines (`"a view on a fused bias"`). `tests/kernel_contraction_view_agrees.rs` (4): plain and batched matmuls with either or both factors transposed and declared by a `Permute`, the kernel byte-identical to the view-free op's, a control that the same bytes bound with the wrong strides change the product (the binding carries the transpose), and the bias decline. Mutation-checked: the bias-view check skipping the bias (1 red), views declined again (4 red). No trait or struct shape change. Proposed number (after the Elementwise views at 0.32.21, which this stacks on); the PM allocates.

## `0.32.21` — feat (additive): `lift_elementwise_opdef` lifts input views (U2, #113)

An Elementwise op whose inputs are read through `View::Permute`, `Layout`, `Broadcast` or `Reshape` now lifts. `Permute` is lift code: iteration axis `d` indexes producer axis `perm[d]`, so the producer coordinate on axis `perm[d]` is the loop counter of axis `d` and the producer buffer is bound as it is. `Layout`, `Broadcast` (stride 0), `Reshape` and a flipped operand are binding contracts, like a base offset: the caller binds the view's extents and strides on the same storage, and the kernel is the identity one. Every other lift still declines a view (`"a non-identity view"`) because it would ignore it, and a malformed one (wrong length, not a permutation) declines `"an ill-formed view"`. `tests/kernel_view_agrees.rs` (6): rank-2 and two rank-3 permutations (one not its own inverse, which is the only thing that tells the two directions apart), a strided `Layout` slice with a base offset, a broadcast, a same-rank reshape, a flipped operand, `F32`/`F64`/`I32`, and the declines; a control reruns each permute case with the view dropped (traps or differs). Mutation-checked: the permute ignored (2 red), the permutation applied backwards (1 red, the rank-3 case only), the validity check removed (1 red). Open: a view on a Contraction. No trait or struct shape change. Proposed number (after #174's 0.32.20, which this stacks on); the PM allocates.

## `0.32.20` — fix: `oracle::evaluate` on `OpDef::bincount` counted only the first `bins` elements of its input

**Affected: every release from `v0.8.0` through `v0.32.1`** (the line is present in the tags `v0.8.0`, `v0.8.1`, `v0.24.0`, `v0.25.1` and `v0.32.1`, and absent in `v0.7.0`; not bisected between those two). `eval_elementwise` takes the iteration space of a scatter from its *source*, and named the source as `operands[usize::from(idx_op == 0)]`, "the input that is not the index". `bincount` has one input and it is its own index, so that expression named operand 1, the **output**: the oracle walked `bins` cells instead of `len(x)` and counted only the first `bins` elements (14 values into 6 bins gave `[2, 1, 2, 0, 0, 1]`; the right answer is `[4, 2, 3, 0, 0, 1]`). `scatter`, `scatter_add` and `index_add` are unaffected, having a separate value operand. A scatter with a single input now takes that input as its source. This is the very case the comment on that line names ("bincount is the extreme: thousands of elements into a handful of bins") and it had no test; `bincount_counts_its_whole_input_not_the_first_bins_elements` has 14 values into 6 bins and failed before the change with exactly the wrong counts above. **What this changes for a consumer:** the oracle's *answer* for a `bincount` whose input is longer than its bin count; anything that compared a bincount kernel against this oracle at that size was comparing against a wrong reference (a kernel that counted correctly would have been reported as the one in error). The emitted code is unchanged. Found while lifting `bincount` to the kernel layer, where the lifted kernel disagreed with the oracle and was the one that was right. No API change. Proposed number; the PM allocates.

## `0.32.19` — feat (additive): the Elementwise-class lifts accept runtime base offsets (U2, #113)

`check_plain` no longer declines an Elementwise op carrying `BaseOffset::Runtime` on its inputs and/or output. The IR defines the offset as a launch argument added to the operand's base before any address math; the kernel layer's argument buffer already carries that (`TypedBuffer::base_offset`, applied by the interpreter to every access), so the lifted kernel is the offset-free one and the caller binds the offset in the buffer. The plan admits an offset on Elementwise only, so any other access still declines it (`"a runtime base offset outside Elementwise"`), as does a `base_offsets` whose length is not `n_inputs`. `tests/kernel_base_offset_agrees.rs` (3): offsets on every operand at `F32`/`F64`/`I32`, on one operand only, and the declines; each buffer sits in junk padding on both sides, the output's padding is checked untouched, and a control reruns the kernel with an input's offset dropped to show the agreement depends on it. Mutation-checked: the interpreter ignoring a buffer's `base_offset` (2 red), the non-Elementwise decline removed (1 red) and the length check removed (1 red). Open: how a source-emitting backend carries the offset (the U3 seam, no argument ABI). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.18` — feat (additive): `lift_gather_opdef`, the gather lift; the oracle's `ZeroFill` no longer panics on a float output (U2, #113)

`lift_gather_opdef` lifts an `Access::Elementwise` op with one `ReadIndex::Indexed` input (gather, `index_select`, embedding) at any index dtype `I32`/`I64`/`U32` and every `OobPolicy`, byte-identical to the oracle (`tests/kernel_gather_agrees.rs`: full-shape and 1-D broadcast indexes, axis 0 and 1, `F32`/`F64`, a body over a second input, an index corpus of negatives, one-past-the-end and the index type's extremes). The source's extent along the gathered axis is one more scalar parameter; the other lifts still decline a gather (`check_plain`), and a plain op declines with the new `LiftDecline::NotGather`. **Fixed on the way:** the oracle's `ZeroFill` stored `Val::Int(0)` whatever the output dtype, so an `OobPolicy::ZeroFill` gather (embedding's own policy) with a float output panicked in `encode_int` ("encode_int to unsupported dtype F32"); it now stores a float zero for a float output. The oracle zeroes its output, so `Skip` and `ZeroFill` are indistinguishable against it; `policies_differ_on_a_prefilled_output` checks them against their definitions on a pre-filled output. Mutation-checked, each killed by a named test: `CmpGe` to `CmpGt`, `CmpLt` to `CmpLe`, the data read at the counter instead of the clamped index, the clamp's `Min` to `Max` (3 red each), and the `ZeroFill` store dropped (`policies_differ_on_a_prefilled_output` only, as the oracle cannot see it). No trait or struct shape change. Proposed number (after #172's 0.32.17); the PM allocates.

## `0.32.17` — feat (additive): integer windows lift at `I32` and `I64` (U2, #113)

`lift_window_opdef` now lifts `Sum`, `Max` and `Min` pools at `I32` and `I64` (the accumulator is the dtype, as for integer reductions and scans), byte-identical to the oracle over three geometries that pad, stride and dilate (`tests/kernel_int_window_agrees.rs`: wrap-around sums, an all-negative `Max` window and an all-positive `Min` window as controls read from the oracle). An integer `Mean`, a fused post at an integer dtype and the narrower integers decline with a reason. **`RowReduce` stays float-only by the plan's rule** (`RowReduce requires a float dtype`), so there is no integer row reduction to lift; and the plan refuses a window made only of padding (`2*pad_lo <= span`), so the lift's no-valid-tap `Max`/`Min` identity is unreachable through it and is not tested. Mutation-checked: the accumulator start `0` to `1` and an `F64` result local at an integer dtype each turn the new tests red; routing the `Max`/`Min` fold's `int` flag to `false` is an equivalent mutant (an integer is never NaN, so the NaN arm it keeps is dead). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.16` — feat (additive): the U3 artifact/manifest types and the capability set, standalone (U3 rows 1 and 2)

New modules `unpopped::artifact` (`KernelArtifact` `Source`|`SpirV`, `KernelManifest`, `EntryManifest`, `Binding`, `ParamsLayout`, `ToolchainRecord`, `LayoutRule` with no default; `KernelManifest::check`) and `unpopped::capset` (`CapabilitySet`, `Capability`, `CapKey`, `CapValue`, `CapSource` reported/measured/declared, `DenormMode` defaulting to `Unknown`). Types only: the seam hold is in force, so nothing touches `GeneratedKernel`, `Backend` or `Frontend`, and no backend reads them. An unrecorded capability is unknown, never denied (`dtype_support` answers `NotExpressible`); a capability key is recorded once. The variants of `Packing`, `BindingKind` and `CapKey` are the spec sketch, not a ruling. `Params` members of a type with no plain scalar size (FP8, MX) are refused, not skipped. `tests/artifact_and_capability_types.rs` (14 tests); ten seeded mutants, all red. Proposed number; the PM allocates.

## `0.32.14` — feat (additive): integer reductions and scans lift at `I32` and `I64` (U2, #113)

`lift_reduction_opdef` and `lift_scan_opdef` now lift `Sum`, `Prod`, `Max` and `Min` at `I32` and `I64` (every scan direction and exclusivity, every reduction axis set), byte-identical to the oracle (`tests/kernel_int_reduce_scan_agrees.rs`: wrap-around sums and products, an all-negative `Max` row, an all-positive `Min` row, ties). The accumulator is the dtype itself, so the oracle's exact fold with wrapping and the kernel's agree; the scan identities `0`, `1` and the type's extremes are `ConstInt`. An integer `Mean`, a fused post at an integer dtype and the narrower integers decline with a reason (`UnsupportedForm`). The window and row-reduce lifts stay float-only. Mutation-checked, each killed by a named test: scan `Max` identity `lo` to `0`, `Min` identity `hi` to `0`, `Prod` identity `1` to `0` (all `integer_scans_agree_in_every_direction_and_exclusivity`), reduction `Prod` start `1` to `0` (`integer_reductions_agree_over_each_axis`), and an `F64` accumulator for an integer dtype (4 red). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.13` — feat (additive): `I32` row sorts lift, and the kernel interpreter compares integers (U2, #113)

`lift_row_sort_opdef` now lifts an `I32` `RowSort` (every `SortOut`, both orders, full and `TopK`), byte-identical to the oracle (`tests/kernel_row_sort_agrees.rs`: `integer_sorts_agree_in_every_form`, plus a control that the corpus holds both extremes and a tie). Other dtypes decline: `I64` plans but the oracle orders keys through `f64`, which collapses large 64-bit keys, so an exact kernel would disagree; the plan gate does not admit the other integers. The kernel interpreter's `eval_int` gains the six comparisons (1 or 0 at the compute type, operands at their own integer type), which an integer-compute kernel needs for any `If`/`Select` condition. Mutation-checked: `<` to `<=`, `<=` to `<` and `!=` to `==` in the new arm each turn `integer_sorts_agree_in_every_form` red. No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.12` — feat (additive): the fused per-column bias in `lift_contraction_opdef` (tolerance mode, U2, #113)

`lift_contraction_opdef` now lifts `OpDef::contraction_bias` (a plain matmul whose epilogue reads `Input(2..n_inputs)`, a `[N]` bias read at the output column and broadcast over the rows, the oracle's rule) instead of declining `a fused bias input`. The kernel takes each bias as a rank-1 `Read` buffer after `out` (`Input(2)` is buffer 3), so a bias-free contraction keeps its parameters. Same tolerance mode as the other fused epilogues: byte-exact at `F64` compute, at most 2 ulp at `F32`; an ill-conditioned bias states its own bound (`tests/kernel_contraction_agrees.rs`: `a_cancelling_bias_states_its_own_bound`, `s + b` with `b = -0.9 s`, `k = |s / (s + b)|`, bound `ceil(k / 2) + 1`, and the default bound is shown broken so the stated one is needed). An epilogue reading `Input(0)`/`Input(1)` or past `n_inputs`, or a batched contraction with a bias, still declines (`UnsupportedLeaf` / `UnsupportedForm("a batched fused bias input")`). Mutation-checked, all red: the bias read at the row coordinate (3 red), the bias bound to `0` (3 red), the K-sum accumulator rounded to `F32` each step (10 red, 3 of them bias tests). Declines that stay, with the reason: `Mean` scan, `Prod` row-reduce stage and `Prod` window are rejected by the plan builder and the oracle (`plan.rs` Scan combine, `oracle.rs` "RowReduce Prod stage is unsupported", "Window rejects Prod"), so there is nothing to agree with. Proposed number; the PM allocates.

## `0.32.11` — feat (additive): fused post-expressions for `lift_window_opdef` (tolerance mode, U2, #113)

`lift_window_opdef` now lifts a 1-D `Window` pool with a fused post (e.g. a scaled and shifted `Mean`, a `sqrt` of a `Sum`) instead of declining. `Reduced(0)` is bound to the finalised pool value (the `F64` fold, `Mean` divisor and `Max`/`Min` identity as before) rounded once to the compute dtype (`docs/ir-kernel-layer.md` 7.1): byte-exact at `F64` compute, at most 2 ulp at `F32` (NaN equal, infinities exact). A post that reads an `Input` declines (`UnsupportedLeaf`). `tests/kernel_window_post_agrees.rs` (6): `F64` byte-exact and `F32` within 2 ulp for five posts over all four pools and both `Mean` divisors; a control that the tolerance is not vacuous; a wide-accumulator case (`1e8 + 1 - 1e8 ...`, exact value asserted); NaN/infinity cells; the `Input`-in-post decline. Mutation-checked: the post ignored (4+ red), the post bound to the wrong local (4+ red), an `F32`-rounded accumulator inside the tap fold (1 red, `a_wide_accumulator_is_required_under_a_post`; my first corpus for that test (`1, -1e8, 0.5`) let this mutant survive because both roundings land on the same `F32`, so the case is now `1e8, 1, -1e8` inside one window). No trait or struct shape change. Proposed number (assumes #166 takes 0.32.10); the PM allocates.

## `0.32.10` — feat (additive): `lift_row_sort_opdef`, the RowSort lift (U2, #113)

`lift_row_sort_opdef` lifts `Access::RowSort` (`row_sort`, `row_argsort`, `row_sort_indices`, `row_topk`, `row_bottomk`; `F32`/`F64`; ascending and descending; full and `TopK`) to a rank-sort kernel that is byte-identical to the oracle on a corpus of ties, NaNs with distinct payloads, signed zeros and infinities (`tests/kernel_row_sort_agrees.rs`). Integer keys and unstable sorts decline (`LiftDecline::UnsupportedForm`); a non-sort op declines with the new `LiftDecline::NotRowSort`. Additive: one new function and one new variant of a `#[non_exhaustive]` enum.

## `0.32.9` — docs: the U3 spec, execution scopes, memory spaces, resources, `ProgramModel` and the Frontend/Backend seam against Slang's needs (#114)

New `docs/u3-program-model-and-seam.md`. Section 1 lists what the seam assumes today and which of it is CUDA-shaped (source-text artifact, no argument ABI, a dtype-only capability query, name-convention buffers, substring kernel marker and residue list), each with its evidence. Section 2 proposes the U3 data model on top of the kernel layer (scopes and ids, memory spaces, resources, `ProgramModel`, a capability *set* with a subgroup range and reported/measured provenance). Section 3 records the five seam positions with Fuel's review of each (Fuel#514): per-entry manifest with the `Params` layout rule and the toolchain record, a declared resource map with `inferred` provenance, capability set, a measured conformance record per (device, driver, kernel) besides the flags, and Fuel owning the layout dialect as data. Section 4 sketches the types; section 5 lists what changes in the traits when this lands and what each costs; section 6 marks the unknowns UNVERIFIED (Fuel: the `Params` layout rule for 4 kernels; Vulkane: whether the `vulkan:` token set can carry a subgroup range). Docs only; no trait edit before this merges (CireSnave's hold). Proposed number; the PM allocates.

## `0.32.8` — feat (additive): fused epilogues for `lift_contraction_opdef` (tolerance mode, U2, #113)

`lift_contraction_opdef` now lifts a matmul (plain or batched) with a fused epilogue over the K-sum instead of declining: `Reduced(0)` is bound to the `F64` K-sum rounded once to the compute dtype (spec 7.1), byte-exact at `F64` compute and at most 2 ulp at `F32` for a well-conditioned epilogue. An epilogue that reads an `Input` declines (`UnsupportedLeaf`); a fused bias input still declines. `tests/kernel_contraction_agrees.rs` gains 7 tests (the last two state a bound of their own, below): `F64` byte-exact for a scale-and-shift, `tanh` and `sigmoid`; `F32` within 2 ulp; a control that the tolerance is not vacuous; a wide-accumulator case under an epilogue; a batched epilogue. **Finding recorded in the spec (7.1):** the 2 ulp bound only holds for well-conditioned epilogues. `0.37 s + 1` (cancelling near `s = -2.7`) moved by 71 ulp and `silu` at `s = -5` by 3 ulp on this corpus, from one rounding of the K-sum; neither is a lift defect, so the corpus keeps clear of them and the spec says to do the same or state a larger bound with its calculation. `tanh` agrees exactly because the oracle evaluates it at the compute dtype too, so it is no probe of the tolerance. `a_cancelling_shift_states_its_own_bound` and `silu_states_its_own_bound` give each ill-conditioned example the bound `ceil(k / 2) + 1` per cell (`k` the condition number) and show both sides: every cell is inside it, the default 2 ulp is broken somewhere, and the bound is within three times the worst cell (checked by mutating the bound: divided by four, the cells exceed it, 71 and 3 ulp against 22 and 2; multiplied by twenty, it is no longer within three times the worst cell). Mutation-checked: an `F32`-rounded accumulator inside the `k` fold (8 red). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.7` — feat (additive): fused post-expressions for `lift_scan_opdef` (tolerance mode, U2, #113)

`lift_scan_opdef` now lifts a `Scan` with a fused post (`OpDef::scan`) instead of declining. At each position the prefix is rounded once to the compute dtype (`red`), the post reads it as `Reduced(0)` and the elements loaded for that position as `Input(k)`, in both directions and both exclusivities (the exclusive write still happens before the fold). Byte-exact at `F64` compute, at most 2 ulp at `F32` (NaN equal, infinities exact), per `docs/ir-kernel-layer.md` 7.1. `tests/kernel_scan_post_agrees.rs` (5): `F64` byte-exact and `F32` within tolerance for a `sqrt` of a running sum, a prefix divided by `1 + x*x` (reads the element) and a halved running `Max`, in all four direction/exclusivity combinations; a control that the tolerance is not vacuous; a wide-prefix case (`1e8 + 1 - 1e8 + 0.5`); NaN/infinity cells. Mutation-checked: `Input` bound to the wrong local (3 red), the exclusive/inclusive write order swapped (5), an `F32`-rounded prefix inside the fold (2). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.6` — feat (additive): fused post-expressions for `lift_reduction_opdef` (tolerance mode, U2, #113)

`lift_reduction_opdef` now lifts a `Reduction` with a fused post (`OpDef::reduction_post`, e.g. `norm2 = sqrt(Sum(x*x))`) instead of declining. `Reduced(0)` is bound to the finalised fold rounded once to the compute dtype (the tolerance mode of `docs/ir-kernel-layer.md` 7.1): byte-exact at `F64` compute, at most 2 ulp at `F32` (NaN equal, infinities exact). A post that reads an `Input` declines (`UnsupportedLeaf`), as the oracle's plan gate does. New private `kernel_lift/post.rs` holds the shared `Reduced`-binding helpers (`lift_row_reduce_opdef` now uses them). `tests/kernel_reduction_post_agrees.rs` (6): `F64` byte-exact for `norm2`, an RMS norm and a scaled `Max`; `F32` within 2 ulp; a control that the tolerance is not vacuous; a NaN/infinity row; an order/width case (`1e8 + 1 - 1e8 ...`); the `Input`-in-post decline. Mutation-checked: `Mean` division dropped (3 red), the post unlifted (4), an `F32`-rounded accumulator (2). One of my first mutants (rounding the accumulator once after the loop) was equivalent to the lift's own rounding and survived honestly; the replacement rounds inside the fold. No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.5` — feat (additive): `lift_row_reduce_opdef`, the first tolerance-mode lift (U2, #113)

New `kernel_lift::lift_row_reduce_opdef` (in `kernel_lift/row_reduce.rs`) lowers a float `Access::RowReduce` (staged `Sum`/`Mean`/`Max`/`Min` row folds, then a full-width epilogue; `F32` or `F64`) with the oracle's folds (an `F64` accumulator, ascending order, NaN-keeping `Max`/`Min`, `Mean` divided in `F64`). **It is not byte-exact for a non-identity epilogue**: the oracle passes each stage value on as an unrounded `f64`, which the kernel language cannot state inside a compute-dtype expression, so the lift sets `Reduced(s) := Cast(f64 acc -> compute)` (PM ruling 2026-10-29, option a). At `F64` compute that is the identity (byte-exact); at `F32` it is held to at most 2 ulp (NaN equal, infinities exact), written in the test. `docs/ir-kernel-layer.md` gains section 7.1 stating the two modes and that the oracle is a tolerance referee (as for `eval_contraction`'s fused epilogue). Other forms decline with a typed `LiftDecline` (new `NotRowReduce`). `tests/kernel_row_reduce_agrees.rs` (8): identity epilogues byte-exact for all four stage ops; `F64` byte-exact for softmax, a centred quotient and an RMS norm; `F32` within 2 ulp for the same; a control that the tolerance is not vacuous (some row differs between the unrounded and rounded stage value); a wide-accumulator case; NaN/infinity rows; extrema over rows that never cross zero; typed declines. Mutation-checked: wrong stage register, mis-divided `Mean`, an `F32`-rounded accumulator, a perturbed per-element value, an extremum accumulator starting at the sum identity (this last one survived the first corpus and is what `extremum_rows_that_never_cross_zero_agree` is for). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.4` — feat (additive): `lift_window_opdef` (U2, #113)

New `kernel_lift::lift_window_opdef` (in `kernel_lift/window.rs`) lowers a float 1-D `Access::Window` pool (`Sum`, `Mean`, `Max`, `Min`; `F32` or `F64`; identity post-expression; pooled axis innermost) the way the oracle folds it: per output cell, the taps `p = o*stride - pad_lo + kk*dilation` that fall inside the input are loaded, mapped by `pre` and folded in ascending `kk` into an `F64` accumulator; `Mean` divides by `size` (`count_include_pad`) or by the valid-tap count (zero when there is none); `Max`/`Min` keep a NaN and fall back to the monoid identity when no tap was valid; one `Cast` down at the `Store`. The window geometry is baked in as constants; the input extents and `k_out` are `I32` parameters. A fused post-expression, `Prod`, a non-innermost axis and a non-float dtype decline with a typed `LiftDecline` (new `NotWindow`). `tests/kernel_window_agrees.rs` (7): byte equality with `oracle::evaluate` for all four pools, padding, stride, dilation, no padding, a NaN kept by `Max`/`Min`, an order-sensitive `f64` sum, and both `Mean` divisors (with a control that they differ on the corpus). Mutation-checked: the exclude-pad divisor replaced by `size` (3 tests red), the include-pad divisor by the count (1), pad sign (3), dilation ignored (1), the bound off by one (4+), the valid-tap count not incremented (3). Not killable by design: a window with no valid tap (the plan's `2*pad <= span` rule forbids it), so the empty-window identity path is exercised by no test. No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.3` — feat (additive): `lift_im2col_opdef` (U2, #113)

New `kernel_lift::lift_im2col_opdef` (in `kernel_lift/im2col.rs`) lowers a 2-D `Access::Im2Col` at `F32` or `F64` into six nested `For` loops over `n, c, ki, kj, oh, ow` that copy one element per output cell `(n, c*kh*kw + ki*kw + kj, oh*oW + ow)` from `(n, c, oh*sh - ph + ki*dh, ow*sw - pw + kj*dw)`, leaving the typed zero where the tap is outside the input. The scalar layer has no comparison, so "inside" is tested by clamping: `max(0, min(i, extent-1)) - i` is zero exactly when `i` is inside. Window geometry is baked in as constants; the extents `N, C, H, W, oH, oW` are `I32` scalar parameters. Other dtypes and any other access decline with a typed `LiftDecline` (new `NotIm2Col`). `tests/kernel_im2col_agrees.rs` (7): byte equality with `oracle::evaluate` for padded 3x3, batch and channels, stride 2, dilation, a rectangular input and window with different parameters on the two axes, and `f64`, on a corpus of distinct values with a NaN and a negative zero planted. Mutation-checked: pad sign flipped, bound `extent` for `extent-1`, tap row and column swapped, dilation replaced by stride (each turned 3 or more tests red). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.2` — feat (additive): `lift_contraction_opdef` (U2, #113)

New `kernel_lift::lift_contraction_opdef` lowers a float matmul (`ContractionAxes::matmul()` or `batched_matmul()`, `F32` or `F64` compute, identity epilogue, two inputs) into a kernel that does what the oracle does: nested `For` over `[b,] m, n`, an inner `For` over `k` ascending, both factors cast up to `F64` and multiplied there (an `f32` product is exact in `f64`), an `F64` accumulator, one `Cast` down at the `Store`. Operand layouts are the operands' physical strides read at the logical `(m,k)`/`(k,n)` coordinate, which is what `Place::Logical` does, so transposed and broadcast operands need nothing extra. A fused epilogue or bias, a non-float contraction and any other `ContractionAxes` decline with a typed `LiftDecline` (new `NotContraction`). `tests/kernel_contraction_agrees.rs` (6): byte equality with `oracle::evaluate` for plain, transposed (column-major) and batched matmul on a corpus with f32-cancelling magnitudes, NaN, infinities and signed zeros; an f64-compute case with order-sensitive data (1e16, 1, -1e16, ...) that discriminates the `k` order; typed declines. Mutation-checked: a descending `k` loop (4 tests red), rhs coordinate roles swapped (3), accumulator starting at 1 (4). No trait or struct shape change. Proposed number; the PM allocates.

## `0.32.1` — docs: review records

Documentation only; no code change.

## `0.32.0` — feat (BREAKING): `View::Layout { shape, stride }`, a view that carries extents (U6 option B, #117)

New `View` variant: iteration coordinate `c` reads element `base_offset + sum_d c[d] * stride[d]`. `shape` must equal the op's iteration extents (a caller precondition, checked by the oracle, since the structure key still abstracts extents away); `stride` is the truth for that input, so the operand's own runtime strides are not consulted and the operand must carry no key broadcast (write a broadcast as stride 0 in the view). Admitted only on `Access::Elementwise` in v1; strides `>= 0`, extents `>= 1`, rank must equal the iteration rank (`View::is_valid`, `assert_valid_views`); counts as address-affecting like `Permute` (`view_is_addressing`). It says what the four older variants cannot: a strided slice, a reshape of a dense producer to another rank, any one-mode-per-axis `Layout`. `unpopped::view_layout` converts both ways (`layout_to_view` now returns `View::Layout` for a flat layout no producer-relative variant matches, and `None` only for a nested one). The text codec is serde, so the new variant round-trips with no codec change. The oracle reads it (`ViewRead::Strides`); `kernel_lift` already declines every non-`Identity` view, unchanged.

**Downstream:** `View` is deliberately exhaustive, so every `match` over it needs a new arm. In particular **Baracuda's CUDA emitter match on `View` needs a new `View::Layout` arm** (read `offset = base + sum c[d]*stride[d]` instead of the operand's strides). Tests: `tests/view_layout_oracle.rs` (oracle differential over strided / reshaped / broadcast-as-stride-0 reads, four gate panics, round trip); eight seeded mutations (oracle consults operand strides, oracle reverses view strides, extents check skipped, negative stride accepted, rank ignored, not addressing, no axis reversal in the bridge, bridge extent check skipped) each turned a test red. Proposed number; the PM allocates.


## `0.31.13` — feat (additive): `U64` joins the integer table (U1, #112)

`U64` is an integer `CoordInt`/`ConstInt` leaf type, a `Cast`/`Bitcast` endpoint and an integer-arithmetic type (`types::is_index_int`, `is_cast_int`, `typed_bits` 64, `int_range` `0..=u64::MAX`). Arithmetic wraps at 64 bits zero-extended; a float cast to `U64` saturates at `u64::MAX` and NaN is 0. **Limit (PM ruling B, 2026-10-28):** a `ConstInt` literal's payload is still `i64`, so a `U64` literal is `0..=i64::MAX` and a negative one is a typed `IllegalIntLeaf` (never a wrap); larger values are reached by `Cast`, arithmetic or `CoordInt`. Widening the payload (breaking) changes the `Lowering::const_int` seam and waits for it. CpuC spells `U64` constants, arithmetic and `Bitcast` (compiled and compared with the oracle) but declines any `Cast` to or from `U64` with a reason, because its conversion helpers are `long long` based. Behaviour change for callers: `check_cast`/`check_bitcast`/`infer` of `U64` used to be `Err`.

## `0.31.12` — feat (additive): `lift_scan_opdef` (U2, #113)

New `kernel_lift::lift_scan_opdef` lowers a float `Access::Scan` (`Sum`, `Prod`, `Max`, `Min`; inclusive or exclusive; forward or reverse; innermost axis; `F32` or `F64` compute; identity post-expression only; `pre` may be any body over the inputs) into a kernel that does what the oracle does: an `F64` prefix local that starts at the monoid identity, one `Cast` up per pre-mapped element, the fold in the oracle's order (`Max`/`Min` keep a NaN), the prefix written before the fold (exclusive) or after it (inclusive), one `Cast` down per `Store`. The infinite identities are built from their bit patterns (`Bitcast` of an integer constant) so a scan kernel serializes to JSON. Typed `LiftDecline` for `Mean`, an integer scan, an outer-axis scan and a fused post (new `NotScan`). `tests/kernel_scan_agrees.rs`: byte-for-byte agreement with `oracle::evaluate` for 4 monoids x 2 directions x 2 exclusivities, a pre-map, on a corpus with f32-cancelling magnitudes, an all-negative row, NaN first and mid-row, infinities and signed zeros; JSON round trip. Mutation-checked: exclusive ordering, reverse, and the Max, Min and Prod identities each turned tests red when altered. No trait or struct shape change. Proposed number; the PM allocates.

## `0.31.11` — feat (additive): `unpopped::view_layout`, `View` as a `Layout` (U6, #117)

New module, no change to `View`, the key or the text codec. `view_to_layout(view, iter_shape, producer_strides)` builds the `Layout` a view reads (modes in REVERSE axis order, since the oracle iterates last-axis-fastest and a `Layout` first-mode-fastest); `layout_to_view(layout, producer_strides)` returns the one of `Identity`/`Permute`/`Broadcast` that reads identically, and `None` otherwise (nested layout, foreign stride, permute-and-broadcast mix, ambiguous permutation), never a nearest view. Negative (flipped) strides and rank-changing `Reshape` are declined. `tests/view_layout_oracle.rs` checks every rank-2/3 permute, every rank-3 broadcast mask, identity and same-rank reshape against `oracle::evaluate`; six seeded mutations of the recognition rules (axis order, permutation direction, broadcast stride-0 check, reshape strides, ambiguity, broadcast recognition) each turned a test red. Proposed number; the PM allocates.

## `0.31.10` — feat (additive): packed `Select` mask, lane-wise (U1 slice 4, #112)

`Select(c, a, b)` accepts a PACKED condition whose lane count equals the arms': lane `i` of the result is `a`'s lane `i` when `c`'s lane `i` is non-zero, else `b`'s. Each mask lane is tested `!= 0` in its own type exactly as a scalar `Select` condition is (an integer lane by value, a float lane rounded to the compute dtype first: `-0.0` is false, NaN true), and the mask's lane type may differ from the arms'. `types::infer_ty` types it; `types::lane_of` selects the mask's lane (a scalar condition is still the same in every lane); the oracle evaluates it through `lane_of`. A packed `c` over scalar arms or with a different lane count stays `PackedOperand`. No new variants, so additive; the plan gate still declines every packed body and no emitter spells it. Behaviour change for callers: `infer_ty` of a `Select` with a packed condition used to be `Err(PackedOperand)`.
## `0.31.9` — feat (additive): `Layout::select`, `take`, `slice` (with `SliceCrd`) and `tile_to_shape` (U6 part 3, #117)

`select`/`take` pick top-level modes; `slice(&SliceCrd)` fixes some coordinates and keeps others, returning the kept layout and the offset (`kept(j) + offset == self(full coordinate)`); `tile_to_shape(target)` replicates a block to cover `target` as `(block_i, tiles_i)` per dimension, tiles after the whole block (declines non-multiples with `NotDivisible`). New file `layout_algebra/slice.rs`; tests in `tests/layout_algebra_slice.rs`, each against a deliberately broken variant. Proposed number; the PM allocates.

## `0.31.8` — feat (additive): `lift_reduction_opdef`, and the interpreter's mixed-type fallback (U2, #113)

New `kernel_lift::lift_reduction_opdef` lowers a float `Access::Reduction` (`Sum`, `Prod`, `Max`, `Min`, `Mean`; last axis or an axis set; `keepdim` or not; `F32` or `F64` compute; identity post-expression only) into a kernel that does what the oracle does: an `F64` accumulator, one `Cast` up per body value, the fold in the oracle's order, the `Max`/`Min` NaN rule (`!have || v.is_nan() || better`), `Mean` as an `F64` division by the reduced extents, one `Cast` down at the `Store`. A fused post-expression, an integer reduction or a non-last-axis form the oracle also lacks decline with a typed `LiftDecline` (new variant `NotReduction`). The interpreter gains a node-by-node fallback for mixed-type float expressions: the oracle rounds every float operation to one dtype, but a reduction accumulates in `f64` inside an `f32` kernel, so each node runs at its operands' type; a pure compute-dtype expression keeps the oracle path. `tests/kernel_reduction_agrees.rs`: byte-for-byte agreement with `oracle::evaluate` over all five reduce ops, outer-axis and keepdim, f64 compute, a body over the input, on a corpus with f32-cancelling magnitudes, an all-negative row, NaN first and NaN mid-row, infinities and signed zeros. Mutation-checked: the NaN rule, the `have` flag, the Mean divisor, keepdim, the Prod identity and the mixed-type fallback each turned tests red when deleted. No trait or struct shape change. Proposed number; the PM allocates.
## `0.31.7` — feat (additive): `Cast` rows for the OCP MX elements `F4E2M1`, `F6E2M3`, `F6E3M2` (U1, #112)

`F4E2M1`/`F6E2M3`/`F6E3M2` are `Cast` endpoints (`types::is_mx_element`; `float_format` gains their `(ebits, mbits)`). PM ruling A (2026-10-28): a Cast INTO one requires `Saturation::ClampFinite` (`Wrap`/`Clamp` are `IllegalCast` naming the fix), rounds once from the exact value under any of the four `RoundMode`s, saturates every overflow and infinity to the largest finite value (e2m1 6, e2m3 7.5, e3m2 28), turns NaN into `+0` and keeps the sign of zero. **NaN to `+0` is the IR's rule; the NaN behaviour of the vendors' conversion instructions is UNVERIFIED, so an emitter that cannot match it must decline.** The oracle reference (`cast_ref::encode_mx`/`decode_mx`) is cross-checked against a brute-force search of the explicit value grid. An MX value may only be an intermediate directly under a `Cast`: a root or `out_dtype` of an MX type is a typed plan decline (no buffer layout yet), not an oracle panic. No emitter spells them. Behaviour change for callers: `check_cast(F4E2M1, ..)` used to be `Err`.
## `0.31.6` — feat (additive): `Layout::right_inverse` and `Layout::left_inverse` (U6 part 2, #117)

`right_inverse` returns `R` with `self(R(i)) == i` for every `i < size(R)`, chaining the modes whose stride equals the extent covered so far (the two-sided inverse for a bijection onto `[0, size)`); `left_inverse` of an injective layout is `right_inverse((self, complement(self, cosize(self))))` and declines what `complement` declines. Property tests in `tests/layout_algebra_inverse.rs`, each against a deliberately broken variant. Not yet: slicing, `select`/`take`, `tile_to_shape`. Proposed number; the PM allocates.

## `0.31.5` — feat (additive): `unpopped_vocab::layout_algebra`, hierarchical layouts and their algebra (U6, #117)

New pure module: `IntTuple`, `Layout` (`shape:stride`, hierarchical, validated), `LayoutError`, `Swizzle`, `ComposedLayout`. On `Layout`: `size`/`cosize`/`rank`/`depth`/`call`/`crd2idx`/`flatten`/`coalesce`/`composition`/`complement`/`logical_divide`/`logical_product`. No dependency on the IR, `OpDef`, or the Frontend/Backend traits; no `unsafe`, no I/O, checked arithmetic. Strides are `>= 0` (negative declined); `composition` uses CuTe's sufficient divisibility condition and declines some expressible cases. `View` is NOT re-expressed over it yet (later PR, needs the first lane's agreement). Tests: `tests/layout_algebra_properties.rs`, each property run against the real operation and against a seeded-bad variant that must fail. Proposed number; the PM allocates.
## `0.31.4` — docs: the kernel layer v0 spec (U2, #113)

New `docs/ir-kernel-layer.md`: a separate `kernel.rs` artifact (`KernelFn`, `Stmt`, `Place::Logical`) plus one `ScalarExpr::Local(u32)` leaf, the scope and type rules `check_kernel` enforces and the known-bad mutations that pin them, the reference interpreter's semantics, the effects model with its six unknowns marked, the `lift_opdef` plan (Elementwise by nested `For`, since the intent layer has no integer division), and the U2 choices that constrain U3's `ProgramModel` and resource manifest. Written before the code it describes; the code landed in 0.31.0 (types, `check_kernel`) and 0.31.3 (interpreter, Elementwise lift). Docs only. Proposed number; the PM allocates.

## `0.31.3` — feat (additive): the kernel interpreter and `lift_elementwise_opdef`, with the layers-agree differential (U2, #113)

New `oracle::kernel_eval` (`run_kernel`, `KernelArg`, `KernelTrap`): runs a `KernelFn` on one logical thread in plain Rust, reusing the oracle's own evaluator for compute-dtype expressions (so a lifted body is evaluated by the same code as the original) and a small wrapped-integer evaluator for bounds, coordinates and conditions. New `kernel_lift::lift_elementwise_opdef` lowers an Elementwise `OpDef` (single output, identity views, no gather/scatter, body of `Input`/`Const`/`ConstInt` and operators) into a nested-`For` kernel, or returns a typed `LiftDecline`. `tests/kernel_layers_agree.rs`: byte-for-byte agreement with `oracle::evaluate` over every unary and binary op on f32 special values (signed zero, NaN, infinities, subnormals) with a broadcast input, f64, wrapped i32 add/sub/mul, plus, in `tests/kernel_eval_semantics.rs`, the interpreter's own semantics (loop bounds read once, `Break`/`Continue`/`Return`, step limit, typed traps). Mutation-checked: stride handling, integer wrap, `Break` and `Continue` in `While` each turned a test red when deleted (the first corpus missed the last three; tests were added). No trait or struct shape change. Proposed number; the PM allocates.
## `0.31.1` — feat (additive): `Cast` rows for `F16` and `Bf16` (U1, #112)

`F16` and `Bf16` are now `Cast` endpoints, both directions, against `{f32, f32s, f64, i8..i64, u8..u32}` and each other (`types::is_cast_float_endpoint`, `float_format`; `is_cast_float` is unchanged and still means a compute float, so an `F16` compute dtype is still declined by the plan gate). `check_cast` accepts them with the float rules (float to float: `Wrap`/`ClampFinite`; float to int: `Clamp`; int to float: `Wrap`), `Bitcast` accepts `F16`/`Bf16` against 16-bit integers, and `rounding_matters` compares exponent range AND significand (f16 to bf16 and bf16 to f16 are both inexact despite equal width). The oracle reference rounds once from the exact value (`cast_ref::encode_ieee`, all four `RoundMode`s, overflow follows the direction, `ClampFinite` clamps infinities, integers above 2^53 go through round-to-odd so there is no double rounding); it is cross-checked against the hardware `f32` conversion and exhaustively over all 65536 patterns of each format. No emitter spells them yet: CpuC has no C type and declines, Slang is unchanged (baracuda/Fuel own those spellings). Packed elements `F16`/`Bf16` now type, still declined by the plan gate until a packed seam lands. Behaviour change for callers: `check_cast(F16, ..)` and `check_bitcast(F16, U16)` used to be `Err`.

## `0.31.0` — feat (BREAKING): `ScalarExpr::Local` and the kernel layer's types and scope checker (U2, #113)

New leaf `ScalarExpr::Local(u32)` (and `DagNode::Local`): a read of a kernel-layer local. It has meaning only inside a `KernelFn`, so `types::infer`/`infer_ty` refuse it (`TypeError::LocalOutsideKernel`, new variant), the plan gate declines an `OpDef` body containing one (`types::has_local`), and every emitter-facing site declines it (`DeclinedOp::Kernel`, new variant); `ScalarExpr` is exhaustive, so every downstream `match` must choose. `types::infer_ty_in(e, compute, local_types)` types an expression inside a kernel.

New module `kernel`: `KernelFn`, `Param`/`ParamKind`/`BufferRole`, `LocalDecl`, `Place::Logical`, `Block`, `Stmt` (`Let`, `Load`, `Assign`, `Store`, `If`, `For`, `While`, `Break`, `Continue`, `Return`) and `check_kernel`, the scope and type checker with 14 `KernelError`s, each pinned by a known-bad mutation in `tests/kernel_layer.rs` (three of the checks were deleted to confirm their tests go red). Per `docs/ir-kernel-layer.md` (#145): a separate artifact, no `OpDef`/`KernelPlan`/`Frontend`/`Backend` edit. `Stmt::Call` is deferred until there is a module type (spec unknown U-2); the interpreter and `lift_opdef` follow in their own PRs. Proposed number; the PM allocates.

## `0.30.0` — refactor (BREAKING): the CUDA front end leaves the neutral core (ROADMAP P2, #112)

Removed from `unpopped::convert` (feature `convert`): `parse_cuda`, the `CUDA` `Frontend` const, the private CUDA residue list, and the optional `tree-sitter-cuda` dependency (the feature is now `dep:tree-sitter`, `dep:tree-sitter-slang`). Baracuda owns CUDA in this ecosystem and already ships the same three items as `baracuda-cuda-parse` (0.24.0): migrate with `use baracuda_cuda_parse::{CUDA, parse_cuda}`. `Frontend`, `SLANG`, `parse_slang`, `lift_elementwise`/`lift_reduction`/`lift_scan`/`lift` and the eleven shared walkers are unchanged: **no trait or struct shape changes in this release** (the `Frontend`/`Backend` seam is held until the Slang requirements are in). The old P2 hold on "KISS registry repoint (b)" was stale: KISS#514 merged 2026-09-25.

Tests: the CUDA-source tests left with the code (11 are in `baracuda-cuda-parse/tests/convert.rs` with the same bodies; `slang_and_cuda_lift_to_the_same_ir` needs both grammars and moves there). Five walker tests that happened to use CUDA source (`elementwise_and_reduction_lifters_dont_cross`, `scan_reduction_elementwise_are_disjoint`, the single-assignment / reassigned-local pair and the ternary-to-`Select` test) are re-expressed on Slang so the shared walkers keep their coverage here; `a_caller_defined_frontend_lifts_through_the_shared_walkers` now borrows the Slang grammar. New `tests/neutral_core_names_no_cuda_grammar.rs` guards the absence (with controls that find what stays). Proposed number; the PM allocates. Not published.

## `0.29.0` — feat (BREAKING): OCP MX element dtypes `F4E2M1`, `F6E2M3`, `F6E3M2`; KISS corpus re-vendored to `bafbe07` (U1b, #112)

Three new `ElementKind` rows, appended after `U64` (`ALL` 25 -> 28; `ElementKind` is deliberately exhaustive, so every downstream `match` over it must choose: breaking pre-1.0). Tokens `f4e2m1` / `f6e2m3` / `f6e3m2` (KISS-CLASSIFY 6.1-0014..-0016), storage 4 / 6 / 6 bits, kind `float`, usable (not reserved), so the closed vocabulary is 27 tokens. `ElementKind::is_mx_element` is new. An MX element in an accumulator position typed-declines: new `TokenDecline::ElementDtypeAsAccumulator` (token `<acc>` and the `(acc + mp)` field, both the lenient and strict decode) and new `DeriveDecline::ElementDtypeAsAccumulator` (declared, or defaulted to operand 0's dtype for a contraction). Both are additive on `#[non_exhaustive]`/new-variant enums but the `DeriveDecline` addition is breaking for an exhaustive matcher.

Nothing computes with them: `plan::check_dtype_is_a_compute_dtype` declines them (typed `InadmissibleOpInCell`), CpuC and Slang report them unsupported, FKC has no spelling, and no `Cast`/codec row exists (a later slice; the OCP packing convention is unverified, ROADMAP U1b).

Vendored KISS artifacts re-taken from `bafbe07` (spans corpus commits `9336a5b`, `07ccc96`, `68dc233`, `bafbe07`; see `kiss/README.md`): `structure_key_vectors.json` 28 -> 34 positive and 25 -> 27 decline vectors, 66 -> 71 derivation vectors, `dtype_manifest.json` 24 -> 27 rows, and the `source_commit` member is gone upstream, so its assertion and shape pin were removed. Proposed number; the PM allocates.

## `0.28.0` — feat (BREAKING): `ScalarExpr::BitcastPacked`, scalar to packed reinterpretation (U1 slice 4 step 3b, #112)

New `ScalarExpr::BitcastPacked(x, elem, lanes)` (and `DagNode::BitcastPacked`) reinterprets the bits of a scalar as `Packed(elem, lanes)`, lane 0 least significant; `U32` to `Packed(I8, 4)` is the example. Total lane bits must equal the operand's width (`IllegalBitcast`), lanes are 2 or 4 (`BadLanes`), the operand must be scalar (`PackedOperand`). It is the inverse of step 3a's `Bitcast` of a packed value. `ScalarExpr` is deliberately exhaustive, so every downstream `match` over it must choose to handle or decline the new node (PM ruling (a), 2026-10-28). The oracle slices `Extract(BitcastPacked(..), i)` from the operand's bits (`types::lane_of` declines it, since there is no scalar shift node). The optimizer and pattern matcher treat it as opaque and the plan gate still declines every packed body. Proposed number; the PM allocates.

## `0.27.3` — feat (additive): `Bitcast` of a packed value to a scalar (U1 slice 4 step 3a, #112)

`infer_ty` accepts `Bitcast(packed, scalar)` when lane bits times lane count equal the target width (`Packed(I8, 4)` to `U32`; lane 0 least significant); new `types::check_packed_bitcast` names the refusal, and the oracle assembles the bits. A `Bitcast` of a packed value to a mismatched width is now `IllegalBitcast` (it was `PackedOperand`). The plan gate still declines every packed body. Scalar to packed is the later `BitcastPacked` node. Proposed number; the PM allocates.

## `0.27.2` — feat (additive): lane-wise operators on packed values (U1 slice 4 step 2, #112)

`infer_ty` types `Add`, `Sub`, `Mul`, `Fma`, `Min`/`Max`, a whole-value `Select` (scalar condition, packed arms) and `Cast` over packed operands lane-wise (same lane count, no broadcast, scalar rules on the lane types; every other operator still refuses with `PackedOperand`). New `types::lane_of` is the reference meaning of `Extract`; the oracle evaluates through it. The type rules now live in one table (`node_ty`) used by scalar and packed expressions alike; scalar results are unchanged. The plan gate still declines every packed body (no emitter seam yet). Proposed number; the PM allocates.

## `0.27.1` — docs: ROADMAP rows with no owner or blocker now name one (weekly sweep 2026-10-26)

E2-E11, I2, C3-C5, C7, C11, X3 and X7 said only "open"; each now names its owner and its trigger or blocker. No code change.

## `0.27.0` — feat (BREAKING): packed values, `Pack`/`Extract`, `Ty` and `infer_ty` (U1 slice 4 step 1, #112)

**Breaking:** `ScalarExpr` gains the variants `Pack(Vec<ScalarExpr>)` and `Extract(Box<ScalarExpr>, u8)` (and `DagNode` gains `Pack` and `Extract`); every exhaustive match over them must handle or decline the new nodes. Additive: `types::Ty`, `types::infer_ty`, `types::has_packed`, the `TypeError` arms `BadLanes`, `BadLane`, `NotPacked`, `PackedOperand`, `PackedResult`, and `DeclinedOp::Packed`. `infer` is unchanged for every existing body and refuses a packed result with `PackedResult`. The plan gate declines any body containing a packed node (no emitter has a seam yet), so no existing op plans differently. Design: `docs/ir-typed-expressions.md` section 9.

## `0.26.5` — feat (additive, KISS-CLASSIFY-6.8-0018): per-target vector-access byte cap (KISS-CLASSIFY-6.8-0018, KISS#674)

The `vec` width of `sk6` was capped at a literal 16 bytes. It is now the cap the key's target namespace declares: `CellFacts::vec_cap_bytes: Option<u32>` (`None` = `DEFAULT_VEC_CAP_BYTES` = 16). `cuda` and `vulkan` declare 16, so **no existing key moves**; the token set stays `{v1,v2,v4,v8}`. A caller keying a target that declares another cap sets the field; it is the namespace document's value, not a device query (`DeviceCapability::widest_vec_width` is legality on the running part and is unchanged). The vendored derivation corpus gains KISS's three `vec_cap_*` vectors (66 total); a cap that is ignored fails two of them.

## `0.26.4` — fix: integer routing in `lower_expr`/`lower_dag` types every operand (Pip review of #130)

`int_node` routed on the first operand's type only (a `Select`'s first arm), so an emitter that skipped the plan gate and lowered a mixed integer/float node was spelled by `arith`/`select`, or by `int_op` at the first operand's type: a miscompile. Every value operand is now typed; a mix is `Decline::UnsupportedOp { op: DeclinedOp::Integer }` naming the types. Well-typed nodes and the plan gate are unchanged.

## `0.26.3` — fix: Slang `lower()` decline text for i16/u16

The `unpopped-slang` decline text said i16/u16 "wait on vocabulary v5"; v5 shipped (vulkane 0.14.0), so it now says they require `i16` in the target's `<arith>` field. **Error text only, no behaviour change** (`supports_dtype` is unchanged). Adopters that match the old substring `wait on vocabulary v5` must match `require `i16` in the same field` instead. ROADMAP X5.

## `0.26.2` — docs: review records

Documentation only; no code change.

## `0.26.1` — docs: layout/shape frontier (baracuda SA-9) folded into the union design

`docs/ir-union-design.md` section 8b decides output views, rank-changing reshape and general strides (U6), multi-K einsum and TF32 (U7). No code change.

## `0.26.0` — BREAKING: integer index expressions, `CoordInt`, `ConstInt` and integer arithmetic (I1 of #112)

**Breaking, pre-1.0 (second number).** New variants: `ir::ScalarExpr::{CoordInt, ConstInt}`, `ir::DagNode::{CoordInt, ConstInt}`, `backend::DeclinedOp::Integer`, `types::TypeError::{IllegalIntLeaf, IntegerOperand}`; new `Lowering` seams `coord_int`, `const_int`, `int_op` (default: decline) and `backend::IntOp`; every exhaustive `match` over `ScalarExpr`/`DagNode`/`TypeError` gains arms. New public items: `ir::{coord_int, konst_int}`, `types::{check_int_leaf, int_binary_ok, int_spine_type, is_index_int}`.

`CoordInt(axis, T)` is the exact output coordinate (no float round-trip, so no 2^24 bound) and `ConstInt(v, T)` an exact constant, `T` one of `I32`/`I64`/`U32`. Inside a float op, `Add`/`Sub`/`Mul` over integers wrap in two's complement at the type's width (never C's undefined signed overflow), `Min`/`Max` keep the type, the six comparisons yield the compute type's 1/0, and `Select` takes any condition and integer arms. `Div`, unary math, `Fma` and the other binary ops refuse an integer operand with `TypeError::IntegerOperand`; an integer COMPUTE dtype is unaffected. The plan gate admits an integer value anywhere `infer` accepts it (it was root-or-under-`Cast` only); the optimizer returns such a body unchanged. Spec: `docs/ir-typed-expressions.md` section 8.

cpu_c spells the constants and every operation (widening to an unsigned type for the wrapping forms); it has no strided schedule, so it declines `CoordInt` through the default seam, as it does `Coord`. **Baracuda's CUDA emitter needs `coord_int`, `const_int` and `int_op` to lower these**; until then it declines naming the leaf.

Proof: `tests/integer_index_expressions.rs` (type rules each with a control, gate, oracle at the extremes) and a real-compiler differential over 3 types x 6 edge constants x 11 forms (136 kernels) against the oracle's exact `i128` evaluation; a mutation of the `Sub` spelling turned it red.

## `0.25.1` — test fix: exact powers of two in the optimizer tests

Two optimizer tests looped `k` over `-1074..=1023` with `f64::powi(k)`, which is `1 / 2^-k` on some libms; `2^1074` overflows, so the subnormal powers of two came out `0` there and the tested population differed by platform. They now build `2^k` from its bit pattern (`pow2_f64`), and a test pins it at `k = 1023, -1022, -1023, -1074`. Test-only; no public API change. Found by the 0.25.0 libm sweep (a `powi(-130)` fixture that was `0.0` on Linux).

## `0.25.0` — BREAKING: numerics qualifiers, `ScalarExpr::Qualified` (I1 of #112)

**Breaking, pre-1.0 (second number).** New variants: `ir::ScalarExpr::Qualified`, `ir::DagNode::Qualified`, `backend::DeclinedOp::Qualified`, `pattern::PatternError::QualifiedUnsupported`; new `Lowering::qualified` seam (default: decline); every exhaustive `match` over `ScalarExpr`/`DagNode` gains an arm. New public items: `ir::{Numerics, QualOp}`, `Expr::{qualified, rounded, ftz, approx}`, `numerics::{eval_qualified_f32, approx_within, ftz_f32, APPROX_ULP, LOG2_ABS_FLOOR}`, `types::has_qualified`.

`Qualified(op, Numerics{round, ftz, approx})` evaluates one of `Add`/`Sub`/`Mul`/`Div`/`Fma`/`Sqrt`/`Rsqrt`/`Recip`/`Exp2`/`Log2` under an IEEE directed rounding mode, PTX-style flush-to-zero (operands and result, sign kept) and/or an approximate form with a stated bound (4 ulp of f32 on the finite-normal domain; `Log2` with a 2^-20 absolute floor). Spec: `docs/ir-numerics-qualifiers.md`. v1: f32/f32s, Elementwise, single output, not combined with `Cast`/`Bitcast`. The optimizer returns such a body unchanged; pattern derivation and recipes decline it. A backend that cannot honour a qualifier DECLINES (it never lowers the bare operation): cpu_c spells nearest-even, `ftz` and `approx` (as the exact function) and declines every directed mode naming it; Slang declines `Qualified`; the CUDA emitter declines until baracuda spells `__fadd_rd`-style forms.

Proof: the directed-rounding reference is checked against exact `i128` integer rounding (add/sub/mul/fma, bracket checks for div/sqrt, an IEEE 7.4/6.3 overflow and zero-sign table); `ftz` is compiled and run through a real C compiler lane by lane with a no-`ftz` control; `approx` forms are compiled and checked within the bound over 199 lanes per operation with a failing control; seven reference mutations and six cpu_c mutations each turned a test red.

## `0.24.1` — numerics qualifiers: the spec (docs only)

`docs/ir-numerics-qualifiers.md`: `ScalarExpr::Qualified(child, Numerics{round, ftz, approx})` over `Add`/`Sub`/`Mul`/`Div`/`Fma`/`Sqrt`/`Rsqrt`/`Recip`/`Exp2`/`Log2`; IEEE directed rounding including overflow and zero sign; PTX-style flush-to-zero (operands and result); `approx` as a stated 4-ulp bound on a stated domain, checkable against the oracle; backends that cannot honour a qualifier decline, never drop it. No code; the implementation is 0.25.0 (Part of #112).

## `0.24.0` — BREAKING: typed expressions, `Cast` and `Bitcast` (I1 of #112/#113)

**Breaking, pre-1.0 (second number).** New variants: `ir::ScalarExpr::Cast`, `ir::ScalarExpr::Bitcast`, `ir::DagNode::Cast`/`Bitcast`, `pattern::PatternError::TypedExprUnsupported`; every exhaustive `match` on `ScalarExpr`, `DagNode` or `PatternError` in an adopter must add an arm. Additive: `ir::{RoundMode, Saturation, CastSpec}` (`#[non_exhaustive]` enums), `Expr::cast`/`bitcast`, the `types` module (`infer`, `check_cast`, `check_bitcast`, `TypeError`), `backend::DeclinedOp::{Cast, Bitcast}`, and the lowering seams `Lowering::{cast, bitcast, compute, type_name}` with `LoweringBuilder::{cast, bitcast, compute_dtype, type_name}`. The seams default to a typed decline, so an existing emitter compiles unchanged and declines a typed op.

Every `ScalarExpr` node now has a type (`types::infer`; spec in `docs/ir-typed-expressions.md`). An expression with no `Cast`/`Bitcast` types to the compute dtype at every node, so every existing op is unchanged. `Cast{to, round, sat}` converts a value (float/int in the v1 table: `f32 f32s f64 i8 i16 i32 i64 u8 u16 u32`) with explicit rounding and saturation: float to int is saturating with NaN to 0, so no emitter reaches C undefined behaviour; float narrowing overflows to infinity or, with `ClampFinite`, to the largest finite value. `Bitcast` reinterprets bits between equal widths. Plan gate (`check_typed_admissibility`): Elementwise, single-output, `f32/f32s/f64` compute, store type equal to the body type, and a non-compute-typed value only at the root or directly under another `Cast`/`Bitcast`. The optimizer returns a typed expression unchanged. `unpopped-cpu-c` spells both (rounding other than nearest-even declines for inexact int/float narrowing; float to int supports all four modes); `unpopped-slang` declines. KISS pattern and recipe derivation decline.

Proof: `cpu_end_to_end` compiles and runs 53 kernels (float to 7 integer types in all four rounding modes, int to int wrap/clamp, int to float, f64 to f32 with and without `ClampFinite`, bitcast) over 50 edge values each against the oracle, whose conversion (`cast_ref`) is computed from exact integers and IEEE bits. Five seeded bugs (trunc to floor, no clamp, bitcast as value cast, oracle without `ClampFinite`, oracle NaN to 1) each turn it red. Not in this release: half/fp8/sub-byte endpoints, packed values, integer `Coord`/`ConstInt`/integer arithmetic, rounding/ftz/approx qualifiers, and anything touching fp4/fp6 (D5, CireSnave). Numbered 0.24.0; the PM allocates the final number.


## `0.23.0` — BREAKING: `ScalarExpr::Fma`, the first node of the union IR (I1 of #112/#113)

**Breaking, pre-1.0 (second number).** New variants: `ir::ScalarExpr::Fma`, `ir::DagNode::Fma`, `pattern::PatternError::FmaUnsupported`; every exhaustive `match` on `ScalarExpr` or `PatternError` in an adopter must add an arm. Additive and non-breaking: `backend::DeclinedOp::Fma` (the enum is `#[non_exhaustive]`), `Lowering::fma` and `LoweringBuilder::fma` (the builder defaults to a typed decline, so an existing emitter compiles unchanged and declines `Fma` until it supplies a spelling), and `Expr::fma`.

`Fma(a, b, c)` is `a * b + c` with ONE rounding. It is not `Add(Mul(a, b), c)` and the optimizer never rewrites either into the other (zero rules, pinned by `fma_is_never_folded_or_rewritten`). Admissible at `f32`/`f32s`/`f64`; `f16`/`bf16` miss honestly (a half FMA can only be spelled by widening, fusing and rounding twice), as do integer, complex and bool dtypes (`check_fma_admissibility`, `fma_admissibility.rs`). `unpopped-cpu-c` spells `fmaf`/`fma`; `unpopped-slang` declines (no single-rounding guarantee on every Vulkan device); KISS pattern and recipe derivation decline (no FKC §4.1 op, no confirmed KISS-Ops token). Proof it is fused: `cpu_end_to_end::fma_is_fused_through_a_real_compiler` runs an optimized kernel on an input where one rounding gives 2^-24 and two give 0; replacing `fmaf` with `a*b+c` turns it red. Not in this release: `Cast`/`Bitcast`, rounding and ftz qualifiers, packed values, integer `Coord`/`Select`, the kernel layer (the rest of I1 and I2), and anything touching fp4/fp6 (D5, CireSnave). Numbered 0.23.0; the PM allocates the final number.

## `0.22.19` — I0 of the IR-as-full-union programme: the cooperation ruling replaces idiom-lifting 1a (docs and comments only)

Replaces `idiom-lifting-design.md` 1a and the groupshared "answered" banners with the 2026-10-24 ruling (the IR models cooperation); records design-doc rulings D1-D8 (D5 pending CireSnave, board 290); adds `docs/ir-union-capability-grid.md` (Unpopped's IR beside the seven languages); ROADMAP 6.7 rows U0-U12 link tracking issues #111-#123; fixes the stale `Contraction`/`AxisRole::Batch` doc comments in `ir.rs`, the TF32 comment in `element.rs`, and three stale statements in `joint-gpu-milestone-plan.md`, `normative-seams.md`, `slang-second-blocker-sizing.md`. No behaviour change. The Slang `lower()` i16/u16 message is deliberately untouched (adopters match error text). Numbered 0.22.19; the PM allocates the final number.

## `0.22.18` — the IR as the full union of kernel languages: gap matrix and design (docs only)

`docs/ir-union-design.md` plus seven raw surveys in `docs/ir-union-surveys/` (CUDA, CUTLASS, Slang, CuTe, Mojo, Triton, ThunderKittens). CireSnave's directive (2026-10-24, quoted verbatim in the doc) and the PM rulings: the IR models cooperation; the IR is built from the full union of the seven languages while parser/emitter modules exist only for CUDA, CUTLASS and Slang. The doc consolidates 22 gap rows, proposes an intent layer plus a kernel layer, orders 12 breaking increments (none started), states the module interface for the CUDA, CUTLASS and Slang owners, and lists decisions D1-D8 for the PM. No code.

## `0.22.17` — integer `AtomicAdd` is deterministic for every integer dtype, not four

`ir::is_integer_kind` is documented as a local mirror of `plan::is_int_dtype` but listed 4 of its 11 dtypes (i32, i64, u8, i8). `WriteCombine::is_fp_atomic_add` therefore classed an integer `AtomicAdd` into u32, u64, i16, u16, i4, u4 or b1 as a floating-point atomic add, and the CUDA emitter routed that scatter to the non-deterministic variant. The safe direction, but a wrong claim about an order-independent integer sum. The mirror now lists all 11. Found by the CUDA coverage survey (2026-10-25) and confirmed in source. Test: `atomic_add_integer_classification_matches_plan_for_every_dtype` compares the two over `ElementKind::ALL` (red before the fix on `I16`; green after) and checks that only `AtomicAdd` is ever order-dependent.

## `0.22.16` — ROADMAP records the Slang corpus baseline (E12)

Docs only. `slang_corpus_report` over Fuel's 147 `.slang` kernels (`fuel` `ac29b53c9`, this crate at 0.22.14): 0 accepted, 94 unrecognized, 53 inexpressible (36 `groupshared`, 16 `InterlockedCompareExchange`, 1 `RWByteAddressBuffer`). The first measurement since #22/#25; Fuel uses its own binding layout, so it is the baseline for E13 and not a defect.

## `0.22.15` — ROADMAP records the C14 Vulkan NaN measurement

Docs only. C14 is done (`unpopped-harness` 0.0.16, #16): AMD Radeon 610M and RTX 4070 Laptop both show 0 mismatches over all 2^32 f32 inputs on the NaN, infinity and sign-of-zero probes, so no device is measured not preserving NaN and C2 (N2) stays parked. E2 notes that the Slang non-finite constant spelling is fixed (#106) and the declined ops are a different gap.

## `0.22.14` — `unpopped-slang` spells NaN and infinity constants as Slang, not C macros

A body carrying a NaN or infinity constant used to emit `INFINITY` / `NAN`, which Slang does not define: `slangc` failed with `undefined identifier 'INFINITY'`. Found 2026-10-24 by the harness's C14 probe (`|x| == +inf` on a Vulkan device); the crate docs had recorded it as a known seam follow-up, which is no reason to leave it. The `constant` seam now uses `slang_const`: NaN, +inf and -inf become `asfloat(0x7fc00000u)`, `asfloat(0x7f800000u)` and `asfloat(0xff800000u)`; finite constants still go through `const_lit` unchanged, so no existing golden moves. Tests: `non_finite_constants_are_not_spelled_as_c_macros` (fails with the old spelling; verified by restoring it), and the `slangc`-gated `emitted_slang_compiles_with_slangc` gains a NaN/+inf/-inf kernel (run locally with `slangc` 1.4.350.0: ok).

## `0.22.13` — ROADMAP section 6 records the PM's rulings on the audit calls

Docs only. Calls 1, 2, 4, 6, 8, 9, 11 are parked and keep their rows; call 5 (N2) is parked on KISS's recommendation with a new unblocker row (C14, measure a Vulkan device's float-controls); call 3 (`vec_width`) waits on baracuda #252, then this lane writes the plan; call 10 is deferred; call 7 is still to be asked. E2 gains `copysign`/`nextafter` (harness 0.0.15), P6 the binary and ternary corpora, and C15 records #104.

## `0.22.12` — `f8e6m2` is reserved, so there are 21 usable dtypes, not 22

Tests and comments only; no library behaviour change. KISS reported (2026-10-24, KISS-CLASSIFY-6.1-0001): 24 recognized, **21 usable, 3 reserved** (`f8e4m3fnuz`, `f8e5m2fnuz`, `f8e6m2`). `ElementKind::is_reserved` already said so, but `dtype_lowering_coverage.rs` counted two reserved and 22 usable, and passed only because its table carried a row for the reserved `f8e6m2` (as `ByDesign(MX_SCALE)`). That row moves to `the_reserved_dtypes_never_lower`; the table is 21 rows and `usable = 21`. The same "22 usable" in `kiss_byte_match.rs`, `kiss_dtype_manifest.rs`, `docs/normative-seams.md` and `docs/deferred.md` is corrected (and "the other 17" becomes 16). `f8e8m0` stays the one scale-only usable dtype (6.1-0013). The move/compute boundary is still our reading, not a KISS clause (KISS states none; `docs/normative-seams.md` says so).

## `0.22.11` — spec-to-roadmap audit; the docs stop saying `ulp_bound` takes no target

Docs and one comment only; no behaviour change. `ROADMAP.md` gains section 6: 60 rows for every undone item found in 23 spec/design docs and not already a row (open / held / done with the PR; 11 need a CireSnave or PM call). `ulp_bound` has taken an `AccuracyKey { target }` since 95d2ed6, but `docs/conformance.md`, `docs/normative-seams.md`, `docs/deferred.md` and the KNOWN LIMIT comment on `ulp_bound` still said the band is CUDA's for every backend; the claims are replaced, not caveated, and the open dtype and precision-mode axes are stated. The README stops quoting versions (it said `unpopped` 0.2.0, `unpopped-vocab` 0.3.0, emitters 0.14.4 against a 0.22.x workspace) and counts nine migration rows, not eight. `ROADMAP.md` section 4 now says moving `ArchSku` waits on baracuda's registry repoint first.

## `0.22.10` — the two published library crates are declared public API to CodeRipper (`public_api_crates`)

`reachability` counts callers inside one crate, so it listed 179 `pub` items of `unpopped` (98) and `unpopped-vocab` (81) that adopters and this workspace's test crates call. A new workspace-root `.coderipper.toml` declares both packages under `[reachability] public_api_crates`, one entry each with its reason, instead of 179 per-item waivers. All 179 are now printed `[declared-public]` with that reason and none fails the run (measured at coderipper `d14a22b6`, `check reachability --workspace`). This declares, it does not prove: a `pub` item with no caller anywhere is declared public too. No code change, no API change.

---

## `0.22.9` — the lifter states that its two bracket-eats cannot fail (CodeRipper unused-return-values)

`parse_input_ref` and `parse_call` discarded `eat`'s result; both are entered only after the caller peeked the token, so it always succeeds. The result is now bound and `debug_assert!`ed. No behaviour change in release, no API change.

## `0.22.8` — `tools/renamed_names_left_in_prose.py` declares its licence (CodeRipper SPDX, last file)

One comment line. No code, no API change.

## `0.22.7` — docs only: ROADMAP re-baselines CodeRipper on the repinned workflow

No code, no API change.

## `0.22.6` — every `.rs` file declares its licence (CodeRipper licence/SPDX)

One `// SPDX-License-Identifier: MIT OR Apache-2.0` line at the top of each of the 104 `.rs` files, matching `license` in Cargo.toml. No code, no API change.

## `0.22.5` — every `#[allow]` carries a `reason` (CodeRipper lint-suppression)

37 attributes gained a `reason = "..."`; none was removed or widened. No code, no API change.

## `0.22.4` — test only: the `docs/` half of a seam guard moves to `unpopped-conformance` (CodeRipper SUP-004)

`the_declaration_form_is_a_seam` read `../../../docs/normative-seams.md`, outside its crate and so outside the published `.crate`. The doc check is now `a_doc_discussing_plan_body_names_both_access_shapes` in the never-published conformance crate, with a control that it engages. No API change.

## `0.22.3` — docs and CI only: CodeRipper baseline rows, repin portfolio.yml to 30e012b7

No code, no API change.

## `0.22.2` — CI only: advisory CodeRipper portfolio check

Adds a non-blocking `portfolio` job (reusable workflow `ciresnave/coderipper`, pinned by SHA). No code, no API change.

## `0.22.1` — docs only: ROADMAP drops the landed rows (#6, the `0.20.3` publish)

No code, no API change.

## `0.22.0` — BREAKING: `Backend::supports_dtype` returns `DtypeSupport` (closes #6)

`fn supports_dtype(&self, dtype, target) -> bool` becomes `-> DtypeSupport`: `Supported` / `Unsupported` (the device or this backend lacks it: change hardware) / `NotExpressible` (the target's vocabulary cannot say: wait for a spec). `bool` reported both refusals as `false`. The enum is `#[non_exhaustive]`; `DtypeSupport::is_supported()` is the old answer for a caller that only needs to know whether to emit. **Migration:** change the return type; `true` becomes `Supported`, `false` becomes `Unsupported` unless the refusal is "the vocabulary has no token to say" (then `NotExpressible`). A wrong guess between the two declines identically; only the remedy differs. Callers: `.is_supported()`.

In tree: `unpopped-cpu-c` has no vocabulary-gated refusals (the MX scales and `fnuz` pair are `Unsupported` by design). `unpopped-slang`: `i8`/`u8`/`bool` on a target without the `i8` arith token is `Unsupported`; `i16`/`u16` on a target without an `i16` token is `NotExpressible`, because the published `<arith>` vocabulary names no 16-bit arithmetic token (Vulkane's finding: *silence, not denial*). Out of tree: baracuda's CUDA emitter moves in the same release. Variant names are proposed here; Vulkane (who raised it) confirms before merge.

## `0.21.1` — CI only: the published-vs-workspace divergence gate (closes #4)

No code, no API change. `tools/published_divergence.sh` and a `divergence` job in `verify.yml`: for each publishable crate whose declared version is already on the registry, the registry's `src/` must equal the workspace's (`diff -rq --strip-trailing-cr`). A version not yet published passes as unreleased; a registry or network failure fails. The decision uses the sparse index, because `static.crates.io` answers 403 for a file that does not exist. The script runs its own control first (an injected line moves the differing count 0 to 1) and prints its population. Verified locally at `f0f25620`: 4 compared, 0 differ; a line appended to `unpopped-vocab` makes it exit 1; a bumped, unpublished `unpopped-slang` is reported unreleased.

## `0.21.0` — BREAKING: the per-device decline (`ExactnessRecord` names what it was baked against; `Admission`; the ledger file)

Step 2 of `docs/design-per-device-decline.md`, with the PM's rulings of 2026-10-22. Pre-1.0, so the second number is the major.

**Breaking, all in `unpopped::exactness` and its readers:**
- `DeviceStamp::new(hw, driver, compiler_version, compiler_args)` and a new `DeviceStamp::compiler_version`, part of the stamp's identity: a `slangc` upgrade now invalidates a record (it did not before; the arguments do not carry the version).
- `ExactnessRecord` is `#[non_exhaustive]` and gains `kernel_hash`, `emitter_version`, `coverage` (`Coverage { kind: Exhaustive | Sampled, tuples, seed }`) and `extra` (fields a newer writer added, kept on write). `ExactnessRecord::new` takes `kernel_hash`, `emitter_version`, `coverage`.
- A record applies only to a kernel with the same `kernel_hash`, and **only an `Exhaustive` `Exact` admits**: a sampled `Exact` is kept as evidence and admits nothing (it did before; the module docs always said it could not). A sampled `Flushes` still declines.
- `ExactnessLedger::lookup(stamp, kernel_hash, body, dtype)` takes the hash. `contract_with_exactness` and `required_fidelity_with_exactness` take `Option<Measured>` (`Measured::new(stamp, kernel_hash, ledger)`) instead of a `(stamp, ledger)` pair, and `MeasuredOn` gains `kernel_hash`.

**Added:** `ExactnessLedger::find` (`Finding::Exact | Withheld(Unmeasured | Flushes | StaleKernel | SampledOnly)`; `Unmeasured` stays distinct from `Flushes`); `ExactnessLedger::admit(stamp, kernel_hash, body, dtype, Requirement)` returning a typed `Admission { Admitted, ClaimWithheld(..), Declined(..), UseArgs(ArgsOffer) }` that Unpopped never turns into an error (the adopter chooses; Fuel owns the ledger location, measure-on-first-run and applying `UseArgs`); `AdmissionTally` (the reporter for the safe failure, per stamp and reason); and the ledger file, JSON Lines, schema `unpopped-exactness-ledger/1`, owned here (`ExactnessRecord::to_line` / `parse_line`, `ExactnessLedger::to_jsonl` / `parse_jsonl`). An unreadable line is a counted `LineError` with its line number, never a panic and never dropped silently; unknown fields round-trip. The wire form is the one `unpopped-harness` 0.0.9 already writes, pinned by a test with a literal line.

**Not here:** `emitter_version` is still a string the producer supplies (Unpopped cannot ask a `Backend` its version; a `Backend` method is a candidate for a later release), and `Backend::supports_dtype` (#6) is its own PR in this release line. `unpopped-harness` moves to this record in its own PR.

## `0.20.21` — docs only: `ROADMAP.md` schedules #6 and #4

No code, no API change. #6 (three-state `supports_dtype`) is scheduled into the 0.21 Breaking minor; #4 stays open until `verify.yml` runs the published-vs-workspace comparison, which is now a roadmap row.

## `0.20.20` — docs only: the per-device decline design (`docs/design-per-device-decline.md`)

A design note, no code, no key bytes, no API change. It separates four gaps (persistence of the ledger, plan-level decline, compiler-argument variants, staleness) and records the PM's rulings: one `ExactnessRecord` type gaining `kernel_hash`, `compiler_version`, `coverage` and `emitter_version` in a 0.21 Breaking minor; `Declined` a typed value the adopter chooses what to do with; Fuel owns the ledger location and applying a variant. `Unmeasured` stays distinct from `Flushes`. The stamp carries `slangc` arguments but not its version, so today a compiler upgrade does not invalidate an `Exact` record.

## `0.20.19` — additive: a device that flushes subnormals declines Exact (`MeasuredOn`, `*_measured`, `*_with_exactness`)

`contract::MeasuredOn { stamp, ledger, dtype }` with `ulp_bound_measured` and `precision_of_measured`; `contract_with_exactness` and `oracle::required_fidelity_with_exactness`. The existing functions are unchanged and delegate with `None` (`AccuracyKey` keeps its shape: a lifetime parameter on it would break every caller). A `Flushes` record for the body on exactly the stamp declines the bound on any namespace (a CUDA relu stops claiming `correctly_rounded`); an `Exact` record admits a non-CUDA body only if the table rates every operator 0 (agreeing with a reference that has an error budget is not correct rounding); no record changes nothing, so an unmeasured device cannot claim Exact. A stamp for another target than the cell's is ignored. Exhaustive 2^32 exists only for unary f32 bodies: a binary or f64 body is admitted only by a measured run, and nothing is extrapolated.

## `0.20.18` — additive: `unpopped::exactness`, the record of what a device measured (PM-allocated)

New `DeviceStamp` (an `HwStamp` plus driver version and compiler arguments), `ExactnessRecord`, `ExactnessVerdict { Exact, Flushes }`, `ExactnessLedger::lookup` and `body_key` (dtype + the IR's serde-JSON, pinned by a test). Nothing reads a ledger yet: the next change wires it into `AccuracyKey` so a `Flushes` record declines Exact. Records apply to exactly their stamp, body and dtype; a changed driver or argument set matches nothing; disagreeing records resolve to `Flushes`. Exhaustive 2^32 exists only for unary f32 bodies, so a binary or f64 body has a record only if a measured run exists, and is declined otherwise (no extrapolation).

## `0.20.17` — docs only: the harness family moved out of scratch

`ROADMAP.md` row 3 and a status line in `docs/harness-family.md`: the harness lives in `ThinkersJournal/unpopped-harness` (cpu-c, CUDA, Vulkan). No code, no key bytes, no API change.

## `0.20.16` — slang: name the subnormal mode (`required_slangc_args`, header line)

Exhaustive 2^32 f32 relu, cpu-c reference vs Slang through `slangc` -> SPIR-V -> Vulkan (`unpopped-harness` 0.0.2/0.0.3, AMD Radeon 610M and RTX 4070 Laptop): the default Slang kernel differs on exactly 8,388,607 inputs, the negative subnormals (the device flushes them in `x < 0.0`, then returns `x`; cpu-c and CUDA return 0). With `slangc -denorm-mode-fp32 preserve` (SPIR-V `DenormPreserve 32`): zero mismatches on both. The mode is a compile argument, not source text.

New `unpopped_slang::required_slangc_args(dtype)` (`-denorm-mode-fp32 preserve` for F32/F32Strict, `-denorm-mode-fp64 preserve` for F64, none for integers). Every float kernel's header gains one comment line, `// slangc: <args>` (comment only: the lifter ignores it; the kernel body, name and cell are unchanged). Module docs: a device must NOT be gated on `VkPhysicalDeviceFloatControlsProperties` alone (the RTX 4070 reports `shaderDenormPreserveFloat32 = false` yet preserves when asked and flushes by default); how a plan declines waits on a `denorm` field in the `vulkan:` token, which is vulkane's vocabulary, not KISS's (KISS lane ruling 2026-10-21). Until then an `Exact` float Slang kernel is only as exact as the flag the consumer passes. Not checked here: the `f64` flag on a device (no f64 run), and the `slangc` self-hosted test still `#[ignore]`.

## `0.20.15` — docs only: `max(x, 0)` does not scrub NaN

`ir.rs` (`UnaryOp::Relu`, `Expr::relu`) said `max(x, 0)` scrubs NaN. That is IEEE `fmax` (`BinaryOp::FmaxIeee`); `BinaryOp::Max` propagates NaN and keeps A on ties, so `Max(x, 0)` is bit-identical to `Relu` (exhaustive 2^32 f32 comparison through cpu-c, Exact tier; other emitters not run). Comments only, no code.

## `0.20.14` — docs only: roadmap row and design note for the harness family

`ROADMAP.md` row 3 and `docs/harness-family.md`: external test/profile harnesses that wrap Unpopped, kept in scratch until a second target runs (CireSnave's request, PM ruling 2026-10-19). No code, no key bytes, no API change.

## `0.20.13` — tests only: mutation audit of `oracle.rs`, cluster 9 (walkers' index arithmetic)

`cargo-mutants` 27.1.0 over the evaluators' index and layout arithmetic. `oracle::walk_pins` pins a top-k row sort with both outputs (each output is sized from its own
operand), a skipping gather (indices just outside the axis write nothing), a scatter whose index operand is longer than its value operand (the walk is over the value
operand), a middle-axis reduction placed by the output strides (collapsed and keepdim), and `required_fidelity` for a u8 mask beside an f32 value (tolerant, not bit-exact).
The three survivors left in these functions are equivalent and are listed with their reasons in the PR. No code, no key bytes, no API change.

## `0.20.12` — tests only: mutation audit of `oracle.rs`, cluster 8 (value plumbing)

`cargo-mutants` 27.1.0 over the plumbing around the evaluators. `oracle::plumbing_pins` pins `raw_sign_masks` (narrow floats only), `round_to_compute`
(through the compute dtype, f64 untouched), `unravel` (last axis fastest), `store_val` (a same-dtype raw value moves verbatim, a different one converts,
a real or integer value into a complex slot gets a zero imaginary part), `alloc_output` (each output of a multi-output op takes its own descriptor), and the
`Neg`, `Abs` and `Select` arms of `eval` on narrow floats (payload-preserving sign edits; the select condition is tested in the compute dtype). No code,
no key bytes, no API change.

## `0.20.11` — tests only: mutation audit of `oracle.rs`, cluster 7 (storage encoders and codecs)

`cargo-mutants` 27.1.0 over the storage encoders and bit codecs. `oracle::encode_pins` pins `encode_int` and `encode_float` for the four-bit and one-bit
dtypes, `encode_complex` (real half low, imaginary half high), `encode_int_as_complex`, the `Val::complex` projection for float, integer and complex
raw values, and `unit_roundoff`. The 28 survivors left in this group are each provably equivalent (a `|` over disjoint bit sets, or a comparison whose equal case returns
earlier) and are listed with their reasons in the PR. No code, no key bytes, no API change.

## `0.20.10` — tests only: mutation audit of `oracle.rs`, cluster 6 (`arith_steps`)

`cargo-mutants` 27.1.0 over `arith_steps`, the count that sizes the derived tolerance band. `oracle::arith_pins` builds expressions whose operands
cost 1, 2, 3 and 5 steps, so a combining `+` that became `-` or `*` cannot land on the right total: leaves cost nothing, infix and named binary nodes cost
one plus both operands, a unary costs one plus its operand, and a `Select` costs only its three subexpressions. No code, no key bytes, no API change.

## `0.20.9` — tests only: mutation audit of `oracle.rs`, cluster 5 (`eval_binary`)

`cargo-mutants` 27.1.0 over `eval_binary`. `oracle::binary_pins` reads back the storage bits of `Copysign`, `Max` and `Min` on `e5m2`, `e4m3fn`,
`f16` and `bf16`: the sign mask, either operand winning, a NaN operand returned with its payload in either position, and a tie between `+0` and `-0`
keeping the first operand's bits (the `f64` detour agrees on every ordinary value and loses exactly those). No code, no key bytes, no API change.

## `0.20.8` — tests only: mutation audit of `oracle.rs`, cluster 4 (`compare`)

`cargo-mutants` 27.1.0 over `compare`. `oracle::compare_pins` checks which rejection each branch of the comparator returns (not just that it
returns `Err`): the first differing element in bit-exact mode, the byte-length case, infinities and NaN in the complex and float paths, the
tolerance band `abs + rel * max(|e|, |a|)` per component for complex, exactly for integers and in `f64` for floats, and that a mixed
complex/real or int/float pair takes the real projection rather than the component-wise or exact-integer path. No code, no key bytes, no API change.

## `0.20.7` — tests only: mutation audit of `oracle.rs`, cluster 3 (`eval_im2col`)

`cargo-mutants` 27.1.0 over `eval_im2col`. `oracle::im2col_pins` checks the evaluator against a direct six-deep loop over
(batch, channel, tap, output position) that never divides or takes a remainder, across non-square, strided, padded and
dilated geometries, a non-zero buffer base offset, and size-1 batch and channel axes (admitted by the plan gate since 0.20.6).
No code, no key bytes, no API change.

## `0.20.6` — fix: the Im2Col, Window and row-sort gates no longer read a size-1 axis as a broadcast

`build_plan` panicked ("output must be forward-dense contiguous" / "input 0 must be a full dense tensor") for ordinary shapes:
an Im2Col with batch 1 beside two or more channels, a single-channel batch (N ≥ 2, C = 1), a Window pooling a row to one
element (a global pool), and a top-1 / arg-max row sort. The key's broadcast mask is over the iteration frame, and an own
axis of extent 1 beside a wider frame axis counts as stride 0 there, so the gates' `bcast.is_empty()` clauses rejected dense
tensors. The clauses are removed: `contig` already reads `Broadcast` for a genuine stride-0 axis of extent > 1, so the
dense-layout clause alone rejects every operand that is not dense. Found while pinning `eval_im2col` (mutation audit of
`oracle.rs`). Gates only loosen: every plan that built before still builds, and no key bytes change. The emitters have not been
exercised on the newly admitted shapes.

## `0.20.5` — tests only: mutation audit of `structure_key.rs` and `oracle.rs`, clusters 1 and 2

`cargo-mutants` 27.1.0. Two earlier test-only PRs merged to `main` **without a version bump**, so `main` stayed at `0.20.4`; their
tests ship in this release: #71 (`structure_key.rs` codec and helper pins, and a `synthesis_lowers_the_optimized_body`
integration test) and #72 (`oracle.rs` cluster 1: the fp8/f16 encoders and the scalar evaluators). This release adds cluster 2: the
fold, row-reduce, scan and window evaluators (`oracle::fold_pins`). The survivors that are provably equivalent are listed in the
PRs. No code, no key bytes, no API change.

## `0.20.4` — tests only: mutation audit of the contraction and plan checks

`cargo-mutants` 27.1.0 over `check_contraction`, `validate_contraction_roles`, `contraction_epilogue_admissible`,
`ContractionDecline`/`PlanError`, `ContractionRoles`, the contraction keyer and the legacy bridge. Survivors became pin tests
(`plan::contraction_check_pins`, `structure_key::contraction_mutation_pins`); the proven-equivalent ones are listed in the
PR. No code, no key bytes, no API change.

## `0.20.3` — tests and docs only: two `allow(dead_code)` and one ignored doctest removed

CireSnave 5.1g (`#[ignore]` and `#[allow(dead_code)]` are last resorts). `oracle.rs` `coverage`: spurious allow
removed. `tests/common`: `OtherStub` moved into `provenance.rs`, its only user, so the shared module no longer
needs a crate-wide `allow(dead_code)`. `sku.rs` `ozaki_slices`: the ```` ```ignore ```` example (it named a crate
we do not depend on) is a real doctest. No code, no key bytes, no API change. One `#[ignore]` remains
(`emitted_slang_compiles_with_slangc`), a documented last resort: see `ROADMAP.md` row 1.

## `0.20.2` — comments only: `rm` is a permission to round, never a requirement

Two comments (the `from_op` bridge in `structure_key.rs`, and `tests/ctr_roles.rs`) said an `f32`
contraction "rounds its inputs". KISS-OPS 6.17-0003 makes `rm` a permission (KISS#593); the comments now
say so. No code, no key bytes, no API change. `ROADMAP.md` refreshed to 0.20.1.

## `0.20.1` — a contraction cell the plan cannot serve is a typed refusal, not a panic

`try_build_plan` gains `check_contraction`: the `Access::Contraction` arm of the plan gate no longer
`assert!`s. A key derived from declared roles (`ContractionRoles`, 0.19.0) can name a cell no `OpDef` pairs
with, so the refusal is reachable by *requesting* a cell and owes a typed decline (KISS-EMIT §6.8-0004).

- **Added** `PlanError::UnservableContraction(ContractionDecline)` and `ContractionDecline`
  (`RolesInvalid`, `KeyHasNoContractionFacts`, `EpilogueInadmissible`, `BatchDisagrees`,
  `BatchNotOutermost`), both `#[non_exhaustive]`, so this is additive. The first three are the old
  asserts, now typed; the last two are new: the op and the key disagree on whether the cell is batched
  (e.g. a rank-3 key whose caller declared no batch axis), and a real batch axis stored inside the matrix
  axes (the v1 emitters bind batch as the outermost stride; a broadcast batch axis is exempt). Rank 4 and
  above is `RolesInvalid` (v1 lowers one batch coordinate).
- **Behaviour:** `try_build_plan` / `try_generate` return `Err` where `build_plan` panicked; `build_plan` is
  the same gate's panicking wrapper, with a similar message. `try_generate` maps it into
  `LowerError::InadmissiblePlan`, so backends inherit the decline without code.
- **Not covered, deliberately:** each backend's own limits (a tile schedule, an accumulator spelling, a
  dtype list). Those remain the backend's decline.

## `0.20.0` — `ContractionAxes` (unpopped-vocab) is now `ContractionRoles` (BREAKING)

`unpopped::ir::ContractionAxes` (the *op's* per-input axis roles) and `unpopped_vocab::ContractionAxes` (0.19.0's
declared M/N/K and batch axes of the *key*) were two public types with one name. The vocab type is renamed, with
what hangs off it, while the surface is new. No behaviour and no token byte changes.

| 0.19.x | 0.20.0 |
|---|---|
| `unpopped_vocab::ContractionAxes` | `unpopped_vocab::ContractionRoles` (same API: `new`, `gemm`, `with_batch_axes`, `batch_axes`) |
| `CellFacts::contraction_axes` | `CellFacts::contraction_roles` |
| `DeriveDecline::ContractionAxesNotDeclared` (wire `ContractionAxesNotDeclared`) | `DeriveDecline::ContractionRolesNotDeclared` (wire `ContractionRolesNotDeclared`) |

`unpopped::ir::ContractionAxes` is unchanged. The 0.19.0 entry below names the old spellings, as shipped.

## `0.19.1` — the derivation vectors are re-vendored from KISS `026feba` (63 vectors)

Tests and docs only; no behaviour, API or token byte changes. KISS#592 corrected its `<acc>` warning
(the undeclared default is operand 0's dtype, not the weight's): one vector is renamed
(`ctr_weight_first_undeclared_accumulator_defaults_to_operand0_dtype`) and one added
(`ctr_weight_second_undeclared_accumulator_defaults_to_operand0_dtype`). Measured: PASS 63 | FAIL 0 |
DECLINE-DIFFERS 0 (of 63).

## `0.19.0` — the ctr stage of KISS 0.4.3: declared M/N/K and batch roles (BREAKING)

KISS 0.4.3's 62 derivation vectors now byte-match (PASS 62, from 35 at 0.18.1; `KNOWN_GAP` is empty).
No `STRUCTURE_KEY_VERSION` change: the token grammar is `sk6`'s.

**One derivation, role-driven.** A contraction's M/N/K and batch axes are *declared*
(KISS-CLASSIFY-6.6-0016, -0023), never read from operand positions; the old positional rank-2/3
deriver, which also hardcoded `<acc>`/`<mp>` from the lhs dtype and differed from the spec on 26 of the
27 new vectors, is gone from the conformant path.

- **Added** `AxisRef`, `ContractionAxes` (+ `ContractionAxes::gemm(rank, batch)` for the plain
  `[B..,M,K].[B..,K,N]` declaration), `BatchRoleDecline`, `CellFacts::contraction_axes`.
- **Derivation:** M/N/K size classes from the declared axes; the batch class is that of the **product**
  of the declared batch extents (a declared extent-1 axis is batched; no batch axis, no `b<class>`, at any
  rank); **rank above 3 derives**; `<acc>` is the declared accumulator, else operand 0's dtype (§6.7-0006;
  the weight's only when the weight is operand 0, so a weight-first caller must declare it); `<mp>` is the
  declared `math_fidelity`.
- **BREAKING — a declared contraction with no `contraction_axes` now declines**
  (`DeriveDecline::ContractionAxesNotDeclared`, this crate's name, as `WeightRoleNotDeclared`). Callers of
  `derive_structure_key{,_token}` that set `contraction_declared` must set the axes
  (`ContractionAxes::gemm(rank, batch)` is the old positional meaning) and, **to keep their 0.18 bytes,
  declare `accumulator` (`f16`/`bf16` -> `f32`, `i8` -> `i32`) and `math_fidelity` (`rm` for `f32`)**:
  the spec default is operand 0's dtype and `st`, so an f16 cell undeclared now keys `.../f16/f16/f16/st`
  where 0.18 keyed `.../f16/f32/f16/st`. Consumers that pin ctr goldens must regenerate them if they move
  to the spec default.
- **The legacy `op` bridge (`structure_key`, `try_structure_key*`) is unchanged in bytes**: it now
  *declares* the positional GEMM roles, the `f32` accumulator and the `f32`->`rm` policy that it always
  implied, and derives through the same role path (pinned by `tests/ctr_roles.rs` and the existing suite).
- **New typed declines:** `ContractionAxesNotDeclared`, `ContractionAxisInvalid`, `WeightRoleOutOfRange`,
  `ContractionNoOutput`, `Batch(BatchRoleDecline)` (`BatchAxisOutOfRange`, `BatchAxisDuplicate`,
  `BatchAxisOverlapsContractionRole`, `BatchAxisNotInOutput`, `BatchAxisNonPositiveExtent`),
  `ReservedContractionDtype`. `ScaleRoleOutOfRange`'s wire name is now `RoleSlotOutOfRange` (KISS's
  spelling, shared with the weight slot); the variant is unchanged.
- **Not decided here:** the key says nothing about whether an emitter can bind these axes. The v1 CUDA
  emitter binds one outermost batch axis; an emitter must decline what it cannot bind (KISS keys any
  declared batch axes, e.g. `ctr_rank4_one_batch_axis_declared`). The old "batch must be storage-outermost"
  decline is no longer a key-time decline.

## `0.18.1` — KISS 0.4.3's 62 derivation vectors are vendored; 27 are pinned as the known gap

Tests and docs only; no behaviour, API or token byte changes. `structure_key_derivation_vectors.json`
is re-vendored from KISS `f88d389` (36 -> 62 vectors: 15 `ctr` token vectors, 12 role-hint declines;
`decline_contraction_out_of_scope` removed) and the harness reads each vector's `contraction`
object where `CellFacts` can express it. Measured: PASS 35 | FAIL 7 | DECLINE-DIFFERS 20. The 27 are
named in `KNOWN_GAP` and asserted exactly, so the follow-up that implements the ctr stage (0.19.0,
Breaking) has to empty the list.

## Unreleased — `0.18.0`: `sk6`, the scale dtype is keyed (BREAKING)

**`STRUCTURE_KEY_VERSION` 5 → 6** (KISS#588, conformance 0.4.0,
KISS-CLASSIFY-6.6-0022). A quantized `ctr` cell keys the dtype of its designated
scale operand as the optional last contraction coordinate `q<dtype>`
(`…/st/qf8e8m0`, `…/st/qf16`). At `sk5` an `f8e8m0` and an `f16` scale derived
one key although they decode the same stored values to different numbers.

- **Every token changes its prefix** (`sk5|` → `sk6|`); an `sk5` token now parses
  to `UnsupportedSchemaVersion { version: 5 }`. Re-derive, do not rewrite: stored
  or announced tokens must be regenerated.
- **`ContractionKey::scale: Option<ElementKind>`** (+ `with_scale`) and
  **`CellFacts::scale_operand: Option<usize>`** (canonical slot, a declared role,
  never inferred). `None` omits the coordinate; every existing caller derives the
  same body as at `sk5`.
- **New declines** in `derive_structure_key`: `ScaleRoleOutOfRange` (a hint naming
  no operand is not silently dropped) and `ReservedScaleDtype`. Both names are
  this crate's. The reader declines a `q` coordinate with an unknown dtype
  (`UnknownDtype`), a reserved one (`ReservedDtype`), a second one, or one outside
  a contraction field.
- **Re-vendored from KISS `86196f7`** (conformance 0.4.0): vectors file 28
  positive / 25 decline, derivation vectors unchanged in outcome (35 PASS, 1 SKIP).

Not covered by KISS's derivation vectors (they exclude `ctr`, KISS#543): the
derivation of `q<dtype>` is pinned only by `tests/sk6_scale_dtype.rs`.

---

## `0.17.3`: the weight role is declared (additive)

**Fixed: `<wdt>` read operand 1 positionally**, which KISS-CLASSIFY-6.6-0019
forbids. Measured at `0.17.0`: `Gemm [W:f8e4m3fn, x:f16, y:f16]` derived
`<wdt>` = `f16` (the activation) while `[x:f16, W:f8e4m3fn, y:f16]` derived
`f8e4m3fn`, so a weight-on-the-left cell got a well-formed, byte-stable token
naming the wrong dtype.

- **`CellFacts::weight_operand: Option<usize>`** names the weight operand (canonical
  slot). `<wdt>` is that operand's dtype.
- **`derive_structure_key` declines a declared contraction without it**:
  `DeriveDecline::WeightRoleNotDeclared`. This name is this crate's, **not in
  KISS's decline vocabulary**. `0.17.0`'s `derive_structure_key` silently read
  operand 1 there; that API is one release old.
- **The `op = Gemm` bridge declares operand 1 and says so**, so no token from
  `structure_key` / `try_structure_key` changes. A caller whose weight is not the
  rhs (`W @ x`, a sibling-scale operand order) moves to `derive_structure_key`.
- **Out-of-range weight slot** is `ContractionOutOfScope`, not an index panic.

Still positional: the M/N/K axis roles (§6.6-0016), and the batch role is
undefined upstream (KISS#543).

---

## Unreleased — `0.17.2`

CI and docs only: `.github/CODEOWNERS` (`* @ciresnave`), a top-level
`permissions: contents: read` in `verify.yml`, and `docs/glossary.md`. No code,
token or API change.

---

## Unreleased — `0.17.1`

Docs only. Adds `ROADMAP.md` at the repository root: the queue, what each item
waits on, and the KISS items this lane consumes with their blobs. No code,
token or API change.

---

## `0.17.0` (breaking; shipped in `0.17.1`, never published on its own)

Moves `STRUCTURE_KEY_VERSION` 4 → 5 and aligns the keyer with KISS-CLASSIFY at
`KISS@ff12265` (KISS#535, KISS#536). **Every non-trivial token changes.** If you
cache on a token, re-derive; an `sk4` token is `UnsupportedSchemaVersion`.

### What changes in the token

| Field | `sk4` | `sk5` | KISS-CLASSIFY |
|---|---|---|---|
| Field 1 | 24 op-family codes (`bin`, `une`, `red`, `gem`, …) | the **derived** cell class: `ctr` `ndx` `rdc` `ew1` `ew2` `ew3` `oth` | §6.5-0006, §6.5-0015 |
| Operand sub-key | five parts | five parts, plus `/dl` or `/dc` iff the operand carries a `quant` record | §6.3-0009a, §6.7-0004 |
| Own extent-1 axis, non-zero stride, frame wider | mask bit clear | bit **set** (an own extent-1 axis counts as stride 0) | §6.6-0008, KISS#520 |
| Innermost axis of a reduction | `v4` / `v8` when aligned | `v1` | §6.5-0009(b) |

### ⚠️ BREAKING (API)

- **`StructureKey::op: OpCategory` is replaced by `StructureKey::cell_class:
  CellClass`.** The token no longer names an op family, so none can be recovered
  from it. `seed_winner` reads `CellClass::Ctr`.
- **`OperandKey` gains `dequant: Option<DequantForm>`; `OperandDesc` gains
  `role: OperandRole` and `dequant_form: Option<DequantForm>`.** All three types
  are `#[non_exhaustive]`; construct through `new` / `with_role` /
  `with_dequant_form`. `OperandRole::Unspecified` keeps the pre-sk5 convention
  (inputs, then the output), so existing callers key as before.
- **`TokenDecline::UnknownOpFamily` is `UnknownCellClass`** (and its wire name),
  and every retired sk4 op code lands there. New variants: `BadOperandSubKey`,
  `BadDequantForm`, `ReduceNotGatedToRdc`, `RdcWithoutReduce`,
  `ContractionPresenceMismatch` (§6.6-0017, §6.6-0010, §6.7-0004).
- **`DeriveDecline` gains** `ReservedDtypeAtOperand0`, `CollapsedReduction`,
  `ReducedAxisOutOfRange` and `ContractionOutOfScope`, with a `wire_name()` in
  the KISS vocabulary.

### New

- **`derive_structure_key` / `derive_structure_key_token`** take `CellFacts`
  (declared contraction roles, index role, reduced axes, accumulator,
  math-fidelity) beside the operands, which is KISS's derivation input
  (§6.6-0012), and put operands with roles in canonical order (§6.6-0014).
  `structure_key` and `try_structure_key` keep their `op` argument and build
  the facts from it through a bridge: `Gemm` declares contraction roles,
  `Indexing`/`Embedding` an index role, a keepdim `Reduction` the axes it folded.
  **That bridge is not an op-to-class table**; the class is still derived from
  the operands.
- **`CellClass`, `DequantForm`, `OperandRole`, `CellFacts`.**

### Fixed: four keyer defects against KISS (measured by baracuda at `0.16.0`)

Each is pinned through both the new and the legacy entry point in
`tests/sk5_keyer_defects.rs`, and by KISS's vectors.

| | Clause | `sk4` | `sk5` |
|---|---|---|---|
| (a) | §6.5-0009(b) | a reduced innermost axis derived `v4`/`v8` | `v1` |
| (b) | §6.6-0009 | a collapsed reduction output was keyed as a non-reduction | typed decline `CollapsedReduction` |
| (c) | §6.6-0009 | a reduced axis at or past the rank was keyed | typed decline `ReducedAxisOutOfRange` |
| (d) | §6.1-0001 | a reserved dtype (`f8e4m3fnuz`, `f8e5m2fnuz`) at operand 0 was keyed | typed decline `ReservedDtypeAtOperand0` |

**Not a defect, and left alone:** a reserved dtype at a *non-primary* operand
still derives. Only operand 0 is a key position (§6.6-0015); KISS ruled this on
2026-10-14 and the sk4 behaviour was right.

### Conformance

Against `kiss/structure_key_derivation_vectors.json` (36 vectors, blob
`697aa543`): **35 PASS, 0 FAIL, 1 skipped**, run as
`cargo test -p unpopped-vocab --test kiss_derivation_vectors -- --nocapture`.
Only vectors with `spec_golden` are spec-anchored; the rest are
reference-deriver output, so agreement there is two derivers agreeing. The one
skip is `decline_contraction_out_of_scope`, which waits on a batch role that is
undefined (KISS#543). The codec leg (`kiss_byte_match.rs`) passes 26 positive
and 21 decline vectors. `[8,0]` derives `da` / `v1`, as KISS reads §6.3-0011.

**Not covered:** a declared contraction. `ctr` cells are keyed as before from
plain `[lhs, rhs, out]` and bias operand lists; the weight role (§6.6-0019) is
still not an input (#31), and a declared contraction whose field cannot be
derived is now a `ContractionOutOfScope` decline instead of a `gem` token with
no contraction field.

### Other

- **Vendored from KISS `ff12265`:** `structure_key_vectors.json`,
  `dtype_manifest.json` and the new `structure_key_derivation_vectors.json`. The
  CRLF/LF re-vendor hold in `kiss/README.md` is lifted (KISS measured 0 CR bytes
  from both generators).
- **`unpopped-vocab` gains a dev-dependency, `serde_json`**, for the derivation
  harness. Its normal dependencies are unchanged.
- **Docs corrected:** the `[8,0]` "deliberately not changed" note below and the
  `docs/deferred.md` "ask KISS for a target-match vector" remedy were both stale
  (the vector has been vendored and asserted since the `bc16715` copy).

---

## `0.16.0` (breaking; published)

### f16/bf16 take FP8's shape: a portable carrier and an emitted codec

The last vendor spelling in the neutral `cfamily` module is gone. baracuda#154's local
shadow keeps every CUDA byte `baracuda-cuda-emit` emits unchanged.

- **`cfamily::scalar_ctype(F16 | Bf16)` returns `"unsigned short"`**, the
  storage carrier, instead of `"__half"` / `"__nv_bfloat16"`.
- **New `cfamily::half_helpers(ElementKind)`**: portable-C99 f16/bf16 codecs
  (`unpopped_f16_load`/`_store`, `unpopped_bf16_load`/`_store`), emitted with
  the kernel. Round to nearest, ties to even; NaN encodes as the canonical
  quiet NaN. Checked bit for bit through a real C compiler against the oracle's
  codec on all 65536 patterns and on 524288 products that need rounding; the
  oracle's codec is itself checked against the `half` crate.
- **`narrow_load_fn` / `narrow_store_fn` name the codec for the halves**, so
  `promote_load_f32`, `demote_store_f32` and `cast_scalar` emit
  `unpopped_f16_load(x)` where they emitted `__half2float(x)`.
- **Removed: `cfamily::half_load_intrinsic` and `half_store_intrinsic`.**
- **`store_expr_of` encodes a uniform half store once, at the store**, as for
  FP8: a half body root is now a plain f32 expression.
- **`unpopped-cpu-c` computes f16 and bf16.**
- **Fix: a narrow-float predicate stored a wrong mask.** The U8 store of a
  `Cmp*` body over FP8 decoded the f32 `0.0`/`1.0` root as if it were a storage
  pattern, so every true lane stored `0`. Live in `unpopped-cpu-c` since FP8
  support; `store_expr_of` now converts from what the root is.
- **kiss-ref `0.3.4` -> `0.4.0`** (`kiss-ref-core`, `kiss-ops-vocab`,
  `kiss-classify-vocab`; KISS contract v3). Its enums are now
  `#[non_exhaustive]`; the in-tree `kiss_ref_diff` test reference panics on a
  `Monoid` it does not know rather than folding it as another. No published API
  of ours changes. `unpopped-cpu-c` takes `kiss-ref-core 0.4.0` as well.

---

## 2026-10-11 — everything at `0.15.0`

### ⚠️ BREAKING — `__expf` / `__logf` no longer lift (they are `Unrecognized`)

`unpopped::lift` and `unpopped::convert` (CUDA frontend) used to map CUDA's
fast-math `__expf` and `__logf` to the exact `UnaryOp::Exp` / `Log`, which the
shared lowering spells `expf` / `logf`. A lift-and-re-emit silently turned an
approximation into the accurate function: a numerics change with no record
(idiom-lifting rule 2, `docs/idiom-lifting-design.md` §2).

- **What used to lift and now is `LiftError::Unrecognized`:** any kernel body
  calling `__expf(x)` or `__logf(x)`. `expf` / `logf` are unchanged.
- **No signature changed:** `unary_fn` is `pub(crate)`. Callers that matched
  `Ok` from `lift_elementwise` on such source now get `Err`.
- **Adopter action:** tests that pin the old mapping must expect
  `Unrecognized` (baracuda's `baracuda-cuda-parse/tests/convert.rs:84` does).
  Spell `expf` / `logf` if the exact function is what the kernel means.
- **Interim shape:** an `Approx` qualifier (§4.3) is still the full fix and is
  not in this release.

## 2026-10-11 — everything at `0.14.6` (CI only)

ci: `cargo deny` job and `deny.toml`; every workflow `uses:` pinned by full
commit SHA. No code, emitted byte or golden moves; the number changes because a
pushed change changes the version.

## 2026-10-11 — everything at `0.14.5` (docs only)

docs: 0.14.4 published, stale claims corrected. No code, emitted byte or golden
moves; the number changes because a pushed change changes the version.

- `README.md` no longer says the emitters are unpublished (false since 2026-08-19).
- `crates/unpopped/README.md` says the emitters are at 0.14.4, not 0.3.0.

## 2026-10-08 — everything at `0.14.4`

### `HalfArith`: the first plan decision that differs by sm (additive)

U1 of the joint P40 (sm_61) / RTX 4070 (sm_89) plan
(`docs/joint-gpu-milestone-plan.md`). No emitted byte or golden moves.

- **`TargetCapabilities` gains `fp16_results_per_clk_per_sm` and
  `fp32_results_per_clk_per_sm`** (`Option<u32>`), transcribed from NVIDIA's
  12.9.1 "Throughput of Native Arithmetic Instructions" table (page sha256
  `06499a0c…`). sm_61 does 2 fp16 results per clock per SM against 128 for fp32;
  sm_89 does 128 for both. The table has no column for 8.7, 10.3, 11.0 or 12.1,
  so those are `None`. `from_queried` leaves both `None`, and
  `with_arith_throughput` attaches sourced figures.
- **`KernelPlan::half_arith()` and `half_arith_for(TargetId)` return `HalfArith`
  (`Native` / `ViaF32`).** `ViaF32` is returned only when both rates are sourced
  and fp16 < fp32, which today means sm_61 only. Everything else is `Native`,
  the behaviour every emitter already has.
- It is a method, not a `KernelPlan` field, because `KernelPlan` is not
  `#[non_exhaustive]` and emitters build it by struct literal.
- Consumer: baracuda-cuda-emit gates its packed native `__h*2` path on
  `Native`. That path is bit-identical to the scalar float path by design, so on
  the P40 this changes speed, not numerics.

### Also in this change set (no API or emitted-byte change)

These merged after `0.14.3` with no version change of their own, and ship under
`0.14.4` (the PM's ruling, 2026-10-07: an unpublished number covers everything
merged under it). The change set is #37–#51, except #49.

- **Docs in the crate:** `telemetry::cuda_target_of` documents that its
  `sm{major}{minor}` format is not injective in principle (#37).
- **Tests:** `unpopped-vocab` pins what the frame broadcast mask says about
  collapsed outputs (`a_collapsed_output_is_absent_not_broadcast.rs`, #38).
  `unpopped` checks that every Qwen3 dense op plans and generates for
  `cuda:sm61` (`qwen3_dense_ops_plan_for_sm61.rs`, U2, #42).
  `unpopped-conformance`'s `golden_regen_checkpoint.rs` follows the
  `docs/deferred.md` split and the 2026-11-05 checkpoint (#43, #45).
- **Repository docs (not in any crate):** the joint P40 (sm_61) / RTX 4070
  (sm_89) milestone plan, `docs/joint-gpu-milestone-plan.md` (#39, kept current
  in #41, #46, #47, #48, #50, #51); `docs/deferred.md` Section B split, with the
  f16/bf16 shadow surface counted as eleven functions (#43, #45); and the
  qwen3_5 linear-attention assessment (#44).

## Released

⚠️ **What reached crates.io, read from its API on 2026-10-03:** `0.11.0`
(2026-09-11), `0.12.0` (2026-10-01), `0.13.0` (2026-10-01), `0.14.0` (2026-10-02), `0.14.1`
(2026-10-03), for all four published crates. `0.14.3` (2026-10-03) was confirmed
from the same API on 2026-10-07; `0.14.2` was never published. `0.14.4` was
published 2026-10-08 (`unpopped-vocab` 21:32:11Z, `unpopped` 21:33:14Z,
`unpopped-cpu-c` 21:33:43Z, `unpopped-slang` 21:33:59Z, all `yanked=false`,
read back from the crates.io API); `unpopped-conformance` is `publish = false`
and stays absent. **`0.11.1`–`0.11.6` existed only in the workspace and were
never published.** A consumer went straight from `0.11.0` to `0.12.0`, so
everything those intermediate numbers carried is listed under `0.12.0`.


## 2026-10-03 — everything at `0.14.3`

### Fixed: telemetry from any compute capability now merges, and every drop is counted

**Behaviour change: H100 telemetry now counts.** `telemetry::merge_reports` used to
stamp a record through `arch_sku_of`, which has answers only for 8.x and 9.x, and
dropped every other capability before the merge saw it (sm_61, sm_70, sm_75,
Blackwell). Its 9.x answer was `cuda:sm90a`, but Fuel keys a Hopper record
`cuda:sm90`, so `merge`'s arch gate (stamp target == key target) rejected every
H100 report as well. Both drops were silent.

- **New `cuda_target_of(major, minor)`:** `cuda:sm{major}{minor}`, digits
  concatenated, no `a` suffix. This is baracuda's `cuda:` rule (it owns the
  namespace, §6.8-0004), and it is the same rule Fuel keys records with.
  `merge_reports` stamps with it.
- **Changed rows, on purpose:** 9.0 now stamps `cuda:sm90` (was `cuda:sm90a`), so
  H100 reports keyed `cuda:sm90` now merge into the `cuda:sm90` cells, where
  before they changed nothing. 8.6/8.7 now stamp `cuda:sm86`/`cuda:sm87` (was
  `cuda:sm80`); Fuel builds no key for those today, so no live row changes.
  6.x, 7.x, 10.x and 12.x now merge into their own targets. 8.0 and 8.9 are
  byte-identical.
- **New `merge_reports_counted`** returns a `MergeReport`: merged records per
  full target token, plus counts for no stamp, no capability, an unformable
  target, an unknown backend, a declined entry, and an arch-gate reject.
  `merge_reports` is the same fold with the report discarded.
- `arch_sku_of` is unchanged. It still answers "which cutlass dispatch cell".

## `0.14.2` (docs only, never published; its content shipped in `0.14.3`)

### Docs only: `TargetId` is the architecture identity; `ArchSku` is a cutlass dispatch SKU

No code, signature or behaviour change. This release records board #106 option C
(2026-10-03), which every affected lane approved with CireSnave's prior authorisation:

- **`TargetId` names every target, CUDA architectures included.** Any
  architecture is spelled as a token (`cuda:sm61`, `cuda:sm100`, …) whether or not
  `ArchSku` has a variant for it. The `unpopped-vocab::target` module docs and
  `TargetId`'s doc now say so.
- **`ArchSku` is re-scoped to a baracuda-cutlass dispatch SKU.** It stays closed
  and exhaustive, with no new variants and no freeze. A missing variant is not a
  missing architecture. Whether to add one (Blackwell `Sm100a`, say) is baracuda's
  call, made for its cutlass dispatch. Its doc also lost a pointer to a ROADMAP that
  this repo doesn't have.
- **`docs/idiom-lifting-design.md` §6:** the planned `ArchSku::Sm61` breaking
  release is marked superseded. No variant is added. The capability row shipped in `0.14.1`.

The `telemetry::merge_reports` drop this entry listed as a follow-up is fixed in `0.14.3`.

## 2026-10-03 — everything at `0.14.1`

### `cuda_capabilities` / `capabilities_for` cover sm_61 through sm_121 (additive)

These rows were missing, so they returned `None`. Each is now transcribed from
NVIDIA's own tables, parsed from the HTML rather than copied by hand. The
sources and the verification state are recorded on `cuda_capabilities`:

| New rows | Source | Toolkit accepts the arch | Verified on hardware |
|---|---|---|---|
| 6.1 | CUDA C++ Programming Guide **12.9.1** | CUDA 12.9 (NVRTC); not 13.x | no (awaits a P40) |
| 10.0, 10.3, 11.0, 12.0, 12.1 | CUDA Programming Guide (13.x edition), Sep 10, 2026 | CUDA 13.3 | no, compile-level only |

**Every existing row was re-checked against the same sources and is
unchanged.**

**Deliberately absent:**
- **10.7**: NVIDIA tabulates it, but CUDA 13.3 doesn't accept it.
- **8.8**: CUDA 13.3 accepts it, but neither table has it.
- Anything below 6.1.

**The two NVIDIA editions disagree on 12.x resident blocks per SM.** The CUDA
12.9.1 edition says 32 and the current edition says 24. The row uses **24**,
the later figure. A launcher must query the device regardless.

This is part of CireSnave's ruling that baracuda supports sm_61 through the
latest architecture via Unpopped's CUDA parse/emit. Nothing in Unpopped's IR is
arch-specific. These rows only inform which schedule variants are worth
offering.

## 2026-10-02 — everything at `0.14.0`

One breaking release that conforms `unpopped-vocab`'s structure-key derivation
to KISS-Classify as of **KISS#517 + KISS#519** (`KISS@bc16715` plus the #519
amendment). Tracking: #31.

⚠️ **Wire-visible. Tokens change for the inputs below.** If you cache on the
token, re-derive the affected entries rather than migrating them.

**Every same-rank cell with ordinary strides keys exactly as in 0.13.0.** The
KISS byte-match vectors and every pre-existing token test pass unchanged.

### Which tokens change

| Input | `0.13.0` | `0.14.0` | KISS-CLASSIFY |
|---|---|---|---|
| A lower-rank operand in a higher-rank cell, e.g. `[256]` with `[128,256]` | mask `00` | mask `01` (in frame coordinates) | §6.5-0014 (as amended by #519), §6.6-0008, §6.6-0013 |
| An own extent-1, stride-0 axis where the frame is wider, e.g. `[1,256]` strides `[0,1]` | mask `00` | mask `01` | §6.6-0008 |
| A trailing unit axis, e.g. `[4,1]` | `d4` (and possibly a packed width) | `da` / `v1` | §6.3-0011 |
| A zero-extent innermost axis, e.g. `[8,0]` | `d8` | `da` / `v1` | §6.3-0011, §6.5-0012 |
| A mixed-rank work class, e.g. `[2,64]` with `[64]` | `grid` (left-aligned frame: 4096) | `block` (right-aligned: 128) | §6.6-0013, §6.5-0010 |
| A token naming `f8e6m2` | parsed and keyed | **typed decline** (`ReservedDtype`) | §6.1-0013 |

**Unchanged on purpose:** a rank-deficient operand is still laid out from its
**own** axes. It is not `br` and not forced to `v1` merely for lacking a frame
axis. KISS#517's first text padded the layout too. That gave im2col's dense and
strided rank-3 outputs the same token, which Unpopped's im2col gate caught.
KISS#519 amended the clause.

### New API: `try_structure_key` / `try_structure_key_token`

§6.6-0021: a scale-type dtype (`f8e8m0`, `f8e6m2`) at operand 0 has no defined
primary dtype, and derivation MUST decline. The new functions return
`Result<_, DeriveDecline>` with `DeriveDecline::ScaleDtypeAtOperand0 { dtype }`.
On every other input they return exactly what the infallible pair does.

**`structure_key` / `structure_key_token` stay, undeprecated for now.** They key
a scale-first list with the scale's dtype, which is non-conformant for that one
input, and their docs say so. `#[deprecated]` arrives in the release that
migrates this workspace's own ~200 call sites.

A scale in any *other* operand slot (the sk4 sibling model) is unaffected.

### Consumers in this workspace

- **The im2col plan gate** now admits mask bit 0, the frame axis a rank-3 output
  cannot span, and still requires the output's own layout to be dense.
- **`contract::index_is_1d`:** a rank-deficient index tensor gathered along the
  **last** axis now reads as a 1-D (broadcast) index. Its frame mask has the
  leading bits set, where its empty own mask used to read as full-shape. This
  is the right reading, but it changes the emitted contract for that input. No
  in-tree test exercises a rank-deficient index.

### Vendored KISS artifacts

- Re-vendored from `KISS@bc16715`, verbatim; the files hash to KISS's blob IDs.
- The Vulkan vocabulary moved 4 → 5. It was re-verified, not just re-pinned: v5
  only adds `i16`/`i64`/`f64` arith names, and no vendored vector names them.
- KISS's §6.8-0002 discriminating target-match pairs are now asserted.

### Not in this release

- The §6.6-0019 weight-role `<wdt>` (the `gem_weight_role_discriminator`
  vector). It needs role hints in the derivation API, and has a separate ticket.
- The stride-0 vs nonzero-stride unit-axis mask question (two tokens for one
  broadcast meaning). The derivation follows the text literally, and KISS has
  raised the question with the PM.

**Cross-checked against an independent implementation:** the `[4,1]` token and
the right-aligned work class match Fuel's own deriver, run on the same inputs.
The #519 examples are pinned as goldens.

> **About the merge commit.** `9574050`, the squash of #32, is titled *"(DRAFT) …
> awaiting baracuda + Fuel sign-off"*. The squash took the PR's title as it stood
> before the sign-offs arrived. Both had landed before the merge, and both are
> recorded on #32: Fuel's by its own re-run (fuel#285), baracuda's as relayed by
> the portfolio PM. Published 2026-10-02 07:43–07:44Z from that commit, in the order
> `unpopped-vocab` → `unpopped` → `unpopped-cpu-c` → `unpopped-slang`.

## 2026-10-01 — everything at `0.13.0`

### ⚠️ Structure keys change for two zero-valued inputs (wire-visible)

Two derivations read zero as "maximally divisible", because zero passes every
`x % n == 0` test. Both were live in `0.12.0` and both are fixed (#29):

| Input | `0.12.0` derived | `0.13.0` derives | KISS-CLASSIFY |
|---|---|---|---|
| A contraction with `K = 0` (rank 2 or 3) | `k_div` `d16` | `da` | §6.5-0012, §6.6-0016 |
| An operand with `align_bytes = 0` (unspecified alignment) | a packed width, e.g. `v4` | `v1` | §6.5-0009 |

**Who is affected:** only callers who build those two inputs. Every other key is
byte-identical; the full workspace and its KISS byte-match vectors pass
unchanged. **If you cache on the token, a cached entry for either input was
keyed under the wrong cell.** Re-derive it rather than migrating it.

**Why it went unnoticed:** the per-operand sub-key reaches the divisibility
ladder only through `inner_axis`, which picks an axis of extent `> 1`, so that
path never passes `0`. The contraction path calls it on the raw K extent. An
outside report of the K case was retracted on the strength of the per-operand
path, and measuring through the public `structure_key` reversed the
retraction. Pinned by `unpopped-vocab/tests/zero_is_not_maximally_divisible.rs`,
whose three tests fail on `0.12.0`.

**Not changed here, changed in `0.14.0`:** an operand whose innermost axis has
extent `0` (e.g. `[8, 0]`) derives `da` / `v1` from axis `rank − 1`, not `d8`
from the outer axis. KISS closed the "active axis" question for §6.3-0011
(innermost active axis is axis `rank − 1`, no non-unit exclusion; §6.5-0012
buckets `E = 0` as `da`). Measured at `0.16.0` and at sk5: `[8,0]` strides
`[1,1]` keys `co/00/v1/da/f`, as KISS's
`innermost_axis_extent_zero_is_axis_rank_minus_1` vector says.

## 2026-10-01 — everything at `0.12.0`

Covers `0.11.1`–`0.12.0`, none of which was published before this.

### ⚠️ BREAKING — the `seam` feature and `unpopped::jit::seam` are removed

`0.11.0` shipped an optional `seam` feature (`seam =
["dep:fuel-kernel-seam-types"]`) and `#[cfg(feature = "seam")] pub mod seam` in
`jit.rs`, which converted Fuel's `PatternNode` into this crate's. Both are gone,
along with the `fuel-kernel-seam-types` dependency (#18).

**Why:** this crate's public API named another project's type, so every major
release of `fuel-kernel-seam-types` forced a major release of `unpopped`. It had
already happened once. A `0.10.3` → `0.11.2` bump put two incompatible
`PatternNode` types into `baracuda-cuda-emit`'s dependency graph.

**Migrate:**
- To synthesize from this crate's own `unpopped::pattern::PatternNode`, call the
  native entry point `unpopped::jit::synthesize(&JitRequest, ..)` directly.
- If you start from Fuel's `PatternNode`, the conversion now lives in
  `baracuda-cuda-emit` (`src/seam.rs`, relocated near-verbatim). That crate
  already depends on `fuel-kernel-seam-types` directly.
- `--all-features` no longer turns on anything but `convert`.

The five tests that reached synthesis only through the seam (happy path,
recursion, three typed declines) now call the native entry point, in
`tests/native_synthesize_reaches_core.rs`. Before this change, no test in the
crate called that entry point directly.

### `convert` (the CUDA/Slang lifter, off by default) lifts more

- **Local variables resolve (#22).** A local that is assigned exactly once is
  substituted into the lifted body. Compound assignments (`+=`) and `++`/`--` count
  as further assignments, so a running accumulator is never mistaken for a
  constant. The crate's own scan-vs-elementwise test caught a first draft that
  missed them.
- **Comparisons and the ternary operator lift (#25)** to `Cmp*` and `Select`.

Both target constructs the lifter previously *refused*: an unresolved
identifier, or an unrecognized comparison token. They are meant to widen what is
accepted, not to change what an already-accepted kernel lifts to. That is the
design intent. No before/after comparison over a corpus has been run to measure
it.

### `unpopped-vocab`: the `cuda:` reserved id block is gone (#15)

The four `cuda:sm*` target tokens were interned at fixed ids `0`–`3`, the last
CUDA-specific vocabulary in this neutral crate. They now intern like every
other namespace's tokens, via `TargetId::parse`. **Only code that relied on a
`TargetId`'s numeric value could notice, and that was always forbidden:** ids
are process-local and never serialized. Tokens and `==` are unchanged.

### Also in this range, with no behaviour change

- **Doc comment correction (#8):** the `VariantFidelity::DeterministicallyDivergent`
  doc comment no longer cites the retracted measurement (see the 0.11.0
  correction below). The fix landed after `0.11.0` was packaged, so `0.12.0` is
  the first published version to carry it.
- **New tests that pin existing behaviour:**
  - the one-version rule (#7);
  - dtype `storage_bits`/`kind` checked against KISS's manifest (#16);
  - `Complex64`'s width (#19).
- **Dependencies:**
  - lockfile refreshed to the latest in-range versions (#20);
  - `kiss-ref-core`/`kiss-ops-vocab`/`kiss-classify-vocab` `0.3.4` (#24), a
    dev-dependency only, never reaching consumers.
- **Design and sizing docs:** #10–#12, #14, #26, #27. The
  `golden_regen_checkpoint` date moved to 2026-10-22 (#28). CI's checkout
  action moved to v7 (#9).

## 2026-09-09 — everything at `0.11.0`

⚠️ **`unpopped-vocab 0.4.0 → 0.11.0`, `unpopped-cpu-c 0.9.0 → 0.11.0`,
`unpopped-slang 0.7.0 → 0.11.0`, `unpopped 0.10.0 → 0.11.0` — the skipped version
numbers are a DELIBERATE UNIFICATION, not a mistake, and this line exists so
nobody re-derives it later.**

**CireSnave's standing rule, quoted:** *"I always want all crates within a project
to use the same version number so developers consuming them know which go with
which."* The exception in that rule is for a **cross-project** pair — an emitter
crate in another project whose number answers *"which Unpopped does this work
with"*. `unpopped-cpu-c` and `unpopped-slang` are **inside** this project, so
their numbers answered nothing and the exception does not reach them.

**`unpopped-conformance` moves too, although it is `publish = false` and has no
external consumer.** Leaving one crate off the shared number recreates the
question the rule exists to close.

### ⚠️ For consumers: one number, written four times, and all four must move together

Before this release a consumer wrote **three different numbers** for four crates.
Now they write `0.11.0` four times.

**Every current pin excludes `0.11.0`, so nothing arrives on a `cargo update`:**

    ^0.10.0  = >=0.10.0, <0.11.0     excludes 0.11.0
    ^0.4.0   = >=0.4.0,  <0.5.0      excludes 0.11.0
    ^0.9.0   = >=0.9.0,  <0.10.0     excludes 0.11.0
    ^0.7.0   = >=0.7.0,  <0.8.0      excludes 0.11.0

⚠️ **A PARTIAL edit resolves two versions of a crate into one graph** — e.g.
moving `unpopped` to `0.11.0` while leaving `unpopped-vocab` at `^0.4.0` gives
`0.4.0` (the direct pin) *and* `0.11.0` (what `unpopped 0.11.0` requires), which
are different types with the same name. **Unification makes that mistake more
visible, not less: four identical numbers make a missed line obvious, where three
different numbers made it look plausible.**


**Remedies issue #4 for TODAY'S INSTANCE ONLY.** ⚠️ Publishing makes published ==
workspace **at one moment**; the member keeps evolving and the gap reopens on the
next unpublished commit. **A green publish is not the class being closed** —
baracuda's argument, and the portfolio gate vulkane is building is the durable
half.

### ⚠️ BREAKING — `VariantFidelity::ReassociatedDeterministic` → `DeterministicallyDivergent`

The old name asserted **reassociation** for every member of the class. The new one
names the class extensionally — deterministic on fixed hardware, different bits
from the default, undirected — and **asserts no mechanism**.

**One selection policy, so one variant** — a fifth with identical semantics is a
distinction no consumer can act on. **The FKC determinism spelling is unchanged
(`same_hardware_bitwise`)**, asserted by `the_fidelity_rename_is_wire_invisible`.

> 🔴 **CORRECTION, 2026-09-11 — this entry originally cited a RETRACTED
> measurement, and the retracted text is immutable in the published `0.11.0`.**
>
> It read: *"baracuda measured a member whose reduction tree was provably
> unchanged and whose bits differed anyway — cache-vs-recompute of an equal
> `expf`, 12,283,172 of 16,777,216 elements, worst 11 ULP, reproducible."*
>
> **That measurement was withdrawn on 2026-09-09 (baracuda#99, closed
> `not_planned`), two days before `0.11.0` shipped.** It had been taken against
> `variants[1]` — which is `prec`, declared `MorePrecise`, whose entire purpose is
> to differ from the base. Measured against `smemrow`'s own kernel: **0 ULP over
> 16,777,216 elements.** `smemrow` is `BitIdentical` and always was.
>
> ⚠️ **So the second mechanism this rename was argued from has NO measured
> instance.** It is recorded in `backend.rs` as a hypothesis rather than an
> observation.
>
> **The name is kept.** The old name asserted a mechanism for every member; this
> one asserts none, and **removing an unsupported claim is not the same act as
> adding one.** Reverting would re-assert *"every member is a reassociation"* on
> evidence no better than what was withdrawn, and would cost the one adopter a
> second 19-site rename. **If the class turns out to be reassociation-only, this
> name is less specific than it could be, which is not wrong.**
>
> **How it happened:** the retraction reached baracuda's issue and two of their
> code comments, and never reached here. ⚠️ **A RETRACTION MUST TRAVEL AS FAR AS
> THE CLAIM DID — and a correction is *more* discoverable than the original while
> still not travelling, because discoverability is pull and propagation is push.
> Nobody goes looking at a number they have already written down.**

### `ulp_bound` no longer declines an expression whose exactness is by construction

An expression built entirely from `BinaryOp::is_int_only` operators has no
rounding step on any hardware, so a **non-CUDA** target now gets `0.0` where it got
`INFINITY`, and `precision_of` rates it `("correctly_rounded", Some(0))` instead
of `("approximate", None)`.

⚠️ **Keyed on `is_int_only`, NOT on `ulp_sum(e) == 0`.** `unary_ulp` rates
`Sqrt`/`Recip`/`Floor` at 0.0 and `binary_ulp` rates
`Copysign`/`Nextafter`/`FmaxIeee` at 0.0 — **those zeros are IEEE claims about a
target's float unit**, exactly the borrowed assertion the namespace gate exists to
refuse. **A CUDA target is untouched**, asserted across four rating tiers.

Found by baracuda while adopting 0.10.0, applying this repo's own rule: *a
prescription that errs conservatively has no complainant.*

### `Access::Contraction` is documented ALWAYS COMPUTED, and its premise is guarded

"No predicate applies" is an answer; its absence read as an oversight. The K-fold
is a sum over products and the variant carries **no operator field at all**.
Guarded by an exhaustive match on `AccumSpec` — **0 exhaustive matches existed
before, so a variant that falsifies the ruling used to compile with 0 errors, 0
clippy warnings and 0 test failures.**

### ⚠️ Why the emitters move at all

`unpopped-cpu-c 0.9.0` and `unpopped-slang 0.7.0` **both require `unpopped =
"0.10.0"`** — measured from their served manifests. For a 0.x crate `^0.10.0`
**excludes 0.11.0**, so publishing `unpopped` alone would strand both emitters on
the old line while every sibling moved. **`baracuda-cuda-emit` declares all four**,
so it would then resolve two `unpopped` versions into one graph — the two-artifacts
defect this release exists to close.

**Source of both emitters is byte-identical to their published versions. They move
because a dependency did, and then again because of the unification above.**

⚠️ **This section was headed *"Why three crates and not one"* until the
unification, and the count was correct when written.** The unification made it
five, and **a heading carrying a stale number is the artifact a reader trusts
most** — it was found by a reviewer's nitpick about an unrelated count two
sections above, which is the only reason anyone re-read this one.

## 2026-09-06 — `unpopped-vocab 0.4.0` · `unpopped 0.10.0` · `unpopped-cpu-c 0.9.0` · `unpopped-slang 0.7.0`

⚠️ **Everything below shipped. It sat under "Unreleased" for forty minutes after
being published** — caught while adding the next entry, which is the only reason
it was caught at all. **A changelog whose "Unreleased" section describes released
work is worse than no changelog: it is the same object as a version number that
no longer matches its code, one level up.**

**Published and verified against the served tarballs; `unpopped-vocab 0.4.0` and
`unpopped 0.10.0` src trees are byte-identical to the merge commit.**

**Version cascade applied 2026-09-06 on the PM's ruling: `unpopped-vocab 0.4.0`,
never `0.3.3`.**

| crate | was | now | why it moved |
|---|---|---|---|
| `unpopped-vocab` | 0.3.2 | **0.4.0** | two behaviour changes, one numeric |
| `unpopped` | 0.9.0 | **0.10.0** | new public fn, a deprecation, and its vocab requirement moved |
| `unpopped-cpu-c` | 0.8.0 | **0.9.0** | ⚠️ **source BYTE-IDENTICAL to the published 0.8.0** — bumped ONLY because a dependency did |
| `unpopped-slang` | 0.6.0 | **0.7.0** | ⚠️ **source BYTE-IDENTICAL to the published 0.6.0** — bumped ONLY because a dependency did |
| `unpopped-conformance` | 0.1.0 | 0.1.0 | `publish = false`; not on the registry |

⚠️ **The two "byte-identical" rows are stated because a reader who sees a version
move with no behaviour change will otherwise assume there was one they cannot
find.** Both were verified by diffing the served `.crate` tarball against the
tree, not by inspection.

### Downstream, measured rather than reasoned

**Registry reverse-dependencies of `unpopped-vocab`: 6, all in this portfolio**
(control: `serde` returns 120,294, so the query works).

    baracuda-cuda-emit / -kernels-types / -types   require ^0.1.0  (an OLD line;
                                                    0.3.x never reached them)
    unpopped / unpopped-cpu-c / unpopped-slang     require ^0.3.2

⚠️ **And the hop that mattered was the one nobody had measured.** baracuda's
**working tree** declares `unpopped-vocab = "0.3.2"` **directly** — measured at
their `origin/main` `2b3292ca`, after fetching, because the local ref was stale.
**So the reassurance "baracuda is caret-pinned `^0.8.7` on `unpopped`, therefore
cannot reach the new vocab" was FALSE**: their direct vocab dependency would have
taken `0.3.3` on the next `cargo update`, bypassing the `unpopped` pin entirely.

**Their exposure to the numeric change is nonetheless zero, measured on their
side:** `Fp8E5M2::from_f32` has **0** call sites in baracuda. **`Fp8E4M3FN` is
unchanged by this release** — 0 diff lines between published 0.3.2 and the tree
mention E4M3, against a control of 5 mentioning E5M2 — so their two E4M3 call
sites are unaffected.


### `unpopped-vocab` 0.3.2 → 0.4.0 — the divergence that forced this release

**Two behaviour changes. Neither could ship as `0.3.3`.** The then-published
`unpopped 0.9.0` requires `unpopped-vocab = "0.3.2"`, a caret range that
**accepts 0.3.3** — so a patch bump reaches every existing consumer on their next
`cargo update`, with no compile error and no version signal.

- **`ElementKind` E5M2 `from_f32` overflow now produces INFINITY, not a saturated
  max-finite.** Overflow at `|x| >= 61440.0` (the midpoint between max-finite
  `57344` and `2^16`; the midpoint itself rounds to infinity, because
  ties-to-even picks the significand ending `00`) returns `sign | 0x7C`.
  Previously it delegated to `float8` 0.7.0, whose E5M2 encoder saturates **every**
  overflow to `0x7B` — including a literal `f32::INFINITY` — while **its own
  decoder maps `0x7C` to infinity**. ⚠️ **This is a NUMERIC change to emitted fp8
  bytes**: a value that encoded as `57344.0` now encodes as `inf`.
- **`winner_of` resolves an exact timing tie deterministically.** Previously
  `sort_by` stability made the winner, its `entry_point`, and the `margin` depend
  on the order the caller pushed candidates. The tiebreak is
  median → implementor code → entry point and carries **no** performance or
  preference meaning. ⚠️ **Emitted dispatch tables can differ for tied cells**,
  which is generated code a consumer has committed.

### `unpopped` 0.9.0 → 0.10.0

- **Added `ir::is_bit_move_row_reduce_output(stages, epilogue)`** — the
  §6.16-0011 classification for the `Access::RowReduce` shape, which had no
  helper at all. Purely additive.
- **Deprecated `ir::is_bit_move_reduce`** — it answers a fold question for shapes
  that may have several folds. Non-breaking; the two replacements have signatures
  that cannot be satisfied without the whole input→output path.
- **Corrected the `RowReduce` gating prescription in `ir.rs`'s field table.** The
  old advice classified an all-move multi-stage fold as *computed*. ⚠️ **It erred
  CONSERVATIVELY, so a consumer following it emitted pessimised-but-conforming
  code and had no symptom to report.**

### `unpopped-cpu-c` 0.8.0 → 0.9.0 · `unpopped-slang` 0.6.0 → 0.7.0

- **Published 0.8.0 source is IDENTICAL to the tree.** No bump needed on its own
  account; it moves only if its `unpopped` requirement does.

---


Versions at or before `unpopped 0.9.0` / `unpopped-cpu-c 0.8.0` /
`unpopped-vocab 0.3.2` predate this file. **Their contents were verified against
the served tarballs rather than reconstructed from memory**, which is the only
claim this file makes about them.
