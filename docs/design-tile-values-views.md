<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Tile values as views: slice, `local_tile` and exact-fit partitions (CuTe 17, 22 to 25, 31; ThunderKittens 1, 3, 6, 39; Mojo 38, 39; Triton 2)

Status: **built** as described under "What changed" (pm-kernels chose this design, 2026-12-13). Views are the sub-tile mechanism. The tile value of board 500 Q1 A ("a tile or tensor value in the IR") is a separate piece, built per `docs/design-tile-and-schedule-plan.md` (`TileTy` and `TileDecl` first, then the tile-value statements). CuTe 17, Mojo 38 and ThunderKittens 1 and 3 ask for the value, which a view does not provide.

## What is already there

- An owning tile is an allocation with a static or dynamic `Layout` (`AllocDecl::layout`, `dyn_layout`).
- The layout algebra (`unpopped_vocab::layout_algebra`) has `slice`, `local_tile`, `local_partition`, `retile`, `TiledMma` and `TiledCopy`.
- A kernel can use all of them today only by writing the index arithmetic out (`tests/kernel_c_recipes.rs`).

## What was missing

The IR could not say "this is a sub-tile of that one", so a front end lowered the partition itself and an emitter could not see it.

## The design

One non-owning declaration and one place.

- `ViewDecl { name, alloc, layout, origin }` in `KernelFn::views`: `layout` is a static `Layout`; `origin` is an integer `ScalarExpr` (a block or thread coordinate times a stride).
- `Place::View { view, index }`: element `origin + layout(index)` of the allocation.

`slice`, `local_tile` and a partition give a `Layout` and a static offset. A run-time coordinate goes into `origin`. A view of a view is composed when it is built, so the IR holds one level. An owning tile value stays an allocation.

## Exact fit

A constructor that tiles or partitions refuses, when the view is built, a shape the tile does not divide exactly (the layout algebra's `NotDivisible`). No statement carries a bounds guard, and no thread is left idle by one. Partial tiles and transposed forms are out of scope.

For a partition copy `TiledCopy::exact` refuses a thread-value layout that leaves an element of the tile out or holds one twice.

`origin` is checked like any index: an element outside the allocation traps in the interpreter. An index past the view's size is not a trap of its own.

## What changed

- `Place` gained `View` and `KernelFn` a `views` field skipped when empty. Both types are `non_exhaustive`, so this is additive.
- A view element in a `Load` or a `Store` is rewritten into its allocation element by `KernelFn::resolve_aggregates`, which the checker, the interpreter and `unpopped-cpu-c` already call. Anywhere else it is refused.
- No value type, no multi-result statement and no matrix multiply over views was added.
- `layout` is a static `Layout`, not a `DynLayout`. `PartitionCopy` (CuTe 27) is a loop over `Place::View`, not a statement.
