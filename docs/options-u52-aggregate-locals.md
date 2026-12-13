<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: aggregate locals (ROADMAP U52, PM Q7 ruled A for aggregates, B for views)

Written 2026-11-28 by `unpopped-leaves` at pm-kernels' [TASK] `roadmap-audit-decisions` (build order 2: a design note first, with the emitter take-chain cost counted). **Options only: no code.**
Q7 A: `Optional`, struct and enum **values** are kernel locals and call arguments (this reopens D-R4-3 for aggregates only). Views and memdesc objects stay `Place::Raw`/`AllocRaw` arithmetic (ruled B, **not touched here**).
Union rows: Slang 36, Triton 52 and 65 (the last two close by the views ruling).

## What exists (origin/main 0.65.2)

- A local is a scalar or a packed value: `LocalDecl { elem, lanes }` (`Copy`, `non_exhaustive`), typed `Ty::{Scalar, Packed}` (`Copy`, `non_exhaustive`).
- A **struct parameter** reaches a kernel as scalar fields already: `ParamKind::Struct { fields }`, each field a scalar local, and `CallArg::Struct(Vec<ScalarExpr>)` passes one by value to a callee's struct parameter (U23).
- A call returns several values as `Stmt::CallTuple` (results are scalar locals). So struct-shaped **returns** already have a spelling: a tuple of scalars.
- The gap: a struct, an optional or an enum cannot be a **local** (a front end must scalarize by hand and the emitter cannot reassemble the struct), and cannot be **passed on** from a local to a call.

## The costs, measured (files naming a sibling node at each repo's origin/main, 2026-11-28)

| Change | Breaks | Files (proxy) |
|---|---|---|
| a new `ScalarExpr` node (aggregate build, field, tag, payload, `is_some`, `unwrap`): `ScalarExpr` is exhaustive | every exhaustive `match` on `ScalarExpr` | files naming `ScalarExpr::Fma`: Unpopped 25, baracuda 3, openclownfish 2, rockfish 1, fishstringer 1, vulkane 0, bonefish 0, fuel 0 = **32** |
| a new `Ty` case (`Ty::Aggregate`): `Ty` is `non_exhaustive` | in-crate matches (additive for consumers) | `Ty::` named in 29 Unpopped files and 3 elsewhere |
| a new `Stmt` (e.g. `SetField`) | the 29-file `Stmt` chain (`docs/options-u55-scheduling-hints.md`) | 29 |
| a field on `LocalDecl` or a list on `KernelFn` (`serde(default)`, skipped when empty) | nothing: both are `non_exhaustive` structs; `LocalDecl::scalar`/`packed` constructors keep working (209 Unpopped files use them) | 0 |
| a new `CallArg` case (`non_exhaustive`) | nothing for a consumer that wildcards; in-crate matches | 0 breaking |

## Options

- **A1: typed aggregate values.** A type table on the kernel, `Ty::Aggregate(id)`, a `LocalDecl` that carries it, and about nine `ScalarExpr` nodes (`MakeStruct`, `Field`, `MakeOptional`, `IsSome`, `Unwrap`, `MakeEnum`, `Tag`, `Payload` ...). The most expressive; **breaking** (the 32-file `ScalarExpr` chain) and every emitter and the oracle must evaluate aggregate-typed expressions.
- **A2 (recommended): locals that form a named group.** `KernelFn::groups: Vec<LocalGroup>` (`serde(default)`, omitted when empty), each `LocalGroup { name, kind, locals }` with `kind` = `Struct { field_names }` | `Optional` (exactly two locals: a `U8` valid flag, then the value) | `Enum { variant_names }` (a `U32` tag, then the payload slots, each variant's payload a prefix of them). The values are still **scalar locals**: no new `ScalarExpr`, `Stmt` or `Ty`; the group says which locals an emitter reassembles into a struct (`struct S { ... }`, `Option`/`std::optional`-shaped, a tagged union) and gives the names. `CallArg::Group(id)` (additive) passes a group to a callee's `ParamKind::Struct` parameter whose field types match; a struct-shaped return is the existing `CallTuple` whose result locals are a group. **Additive**: nothing breaks.
- **A3: scalarization stays the front end's job** (status quo, plus an annotation). Cheapest, but the emitter cannot reassemble a struct and the request in Q7 A is not met.

## Recommendation: A2, with a path to A1 only if a consumer needs aggregate-typed **expressions**

A2 meets Q7 A for what a kernel does with aggregates (hold them in locals, pass them to calls, return them from calls) because every use of an aggregate in the kernels surveyed is "build it from scalars, read a field, pass it on, branch on its tag", all of which scalar locals already express. A1's typed expressions (a field of a field, an aggregate selected by a condition, an aggregate stored to memory) are the cases A2 cannot say; if one is needed it is an additive follow-up (a `Ty::Aggregate` beside the groups) and then a breaking `ScalarExpr` batch, with the 32-file count above as its price.

## Rules `check_kernel` would add for A2 (each with an accepted control in the tests)

A local is in at most one group; a group's locals are declared and typed as its kind requires (an `Optional`'s flag is `U8`, an `Enum`'s tag `U32`); `CallArg::Group(id)` names a group of the caller and matches the callee's struct parameter field for field; reading a payload slot is a plain local read and **the value of a slot the tag does not select is unspecified, never relied on** (the oracle zero-initialises every local, so the control is deterministic). An aggregate is **never stored to memory** (a `Store` takes a scalar), which is what keeps views and memdesc objects out.

## Oracle and emitters

Oracle: no new evaluation (locals are scalars). cpu-c: a group is emitted as individual locals (a comment names the group); reassembling a `struct` is optional. Other emitters: MAY reassemble, MUST NOT drop a local; a `CallArg::Group` to a struct parameter spells the fields in order (as `CallArg::Struct` does today).

## Review

No hardware, no memory operation, no statement beyond a parameter kind: nothing to review.

## A1 as built (expression slice; A1 is not done)

Two nodes, not the nine and the type table sketched above: `Aggregate(fields)` and `Field(value, i)`. An optional's flag and
value, and an enum's tag and payload, are fields by position, so they need no node of their own. A field is resolved by
rewriting the expression, so there is no `Ty` case, no new statement and no oracle value kind. A `LocalGroup` is the aggregate local: `Stmt::LetGroup` declares it from one value,
`Stmt::AssignGroup` replaces it (all leaves read before any is written) and `Stmt::StoreAggregate` writes one to a buffer at
member offsets the statement carries. All three are rewritten into scalar statements. **Whole-aggregate load built:** `Stmt::LoadGroup { group, buffer, byte_offset,
members }` declares each local of the group from the buffer at `byte_offset + members[i].offset`, rewritten into one `Load` of a
`Place::Raw` per member (not atomic, padding not read); a malformed one (no such group, a member count other than the group's,
no member) is refused by `check_kernel`. A1 has nothing open.

— lane: unpopped-leaves
