<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Tile values as views: slice, `local_tile` and exact-fit partitions (CuTe 17, 22 to 25, 31; ThunderKittens 1, 3, 6, 39; Mojo 38, 39; Triton 2)

Status: **design only**. Nothing here is built. It narrows step T3 of `docs/design-tile-and-schedule-plan.md` to what those rows share.

## What is already there

- An owning tile is an allocation with a static or dynamic `Layout` (`AllocDecl::layout`, `dyn_layout`).
- The layout algebra (`unpopped_vocab::layout_algebra`) has `slice`, `local_tile`, `local_partition`, `retile`, `TiledMma` and `TiledCopy`.
- A kernel can use all of them today only by writing the index arithmetic out (`tests/kernel_c_recipes.rs`).

## What is missing

The IR cannot say "this is a sub-tile of that one", so a front end lowers the partition itself and an emitter cannot see it.

## Proposal

One non-owning declaration and one place.

- `ViewDecl { name, alloc, layout, origin }` in `KernelFn::views`: `layout` is a static `Layout`; `origin` is an integer `ScalarExpr` (a block or thread coordinate times a stride).
- `Place::View { view, index }`: element `origin + layout(index)` of the allocation.

`slice`, `local_tile` and a partition give a `Layout` and a static offset. A run-time coordinate goes into `origin`. A view of a view is composed when it is built, so the IR holds one level. An owning tile value stays an allocation.

## Exact fit

A constructor that tiles or partitions refuses, when the view is built, a shape the tile does not divide exactly (the layout algebra's `NotDivisible`). No statement carries a bounds guard, and no thread is left idle by one. Partial tiles and transposed forms are out of scope.

`origin` is checked like any index: an element outside the allocation traps in the interpreter.

## What changes

- `Place` gains a variant, and `KernelFn` a field skipped when empty: **breaking** for emitters that match `Place`.
- The interpreter resolves a view to its allocation element. `unpopped-cpu-c` spells the same arithmetic or declines by name.
- No value type, no multi-result statement and no matrix multiply over views is added.

## Open choices

1. Whether `layout` may also be a `DynLayout`. Proposed: not in the first slice.
2. Whether `PartitionCopy` (CuTe 27) is a statement over two views or stays a loop over `Place::View`. Proposed: a loop, since a view already states the partition.
