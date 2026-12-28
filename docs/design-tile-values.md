<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Tile values: bind, slice, `local_tile`, exact-fit partition, recast (CuTe 17, 22 to 25; Mojo 38)

Status: **built** (step T3 of `docs/design-tile-and-schedule-plan.md`, on the `TileTy` / `TileDecl` of step T1 and the views of `docs/design-tile-values-views.md`).

## What a view did not give

A view is a name for a sub-tile whose origin is an expression read again at every use. It is not a value: a statement cannot bind one, a second tile cannot be cut from the first, and a tile cannot own its elements.

## The design

- `Stmt::TileBind { tile, from }` binds a declared tile once. `from` is `Alloc { alloc, origin }`, `Slice { tile, at }`, `LocalTile { tile, tilers, coord }`, `Partition { tile, tilers, thread }` or `Recast { tile }`. The origin is evaluated at the bind.
- `Place::Tile { tile, index }` is an element of a tile, in a `Load` or a `Store`.
- A tile that nothing binds owns its storage: a `Private` array of its own.
- The declared layout of a bound tile must have the leaf modes (extents and strides) of the one the source gives; it says how they group. Offsets may be known only at run time; shapes are static.

## Register fragment values (CuTe 20)

A fragment is a tile value in `Private` memory, or any tile. `Stmt::TileMap { dst, args, value }` computes `dst` elementwise from tiles of the same extents: `ScalarExpr::Input(n)` is the element of `args[n]`. It lowers to one scalar load per operand element and one store per element, all loads first, so an emitter writes plain source for its vendor compiler. No pass merges accesses or chooses a packing. At most 1024 elements. `unpopped-cpu-c` refuses the statement by name.

## Tiled copy and MMA objects (CuTe 26, 30)

`KernelFn::tiled_copies` declares a `(thread, value)` layout for each side of a copy, and `KernelFn::tiled_mmas` one for each operand of an `[M, N, K]` tile. `TileFrom::CopyPartition` and `TileFrom::MmaPartition` cut one thread's values as a tile. Both objects are exact: a copy holds every element once on each side, an MMA operand holds every element at least once. They say who holds what and name no multiply, launch shape or asynchronous copy. The copy itself is a `Stmt::TileMap` of `Input(0)` (CuTe 40), with the fill and `axpby` forms other expressions of the same statement.

## Lowering

`KernelFn::resolve_aggregates` rewrites a bind into a `Let` of the tile's first element (an `I32`), and an element into the `Place::Alloc` or `Place::AllocRaw` it names. The checker, the interpreter and `unpopped-cpu-c` call it already, and an emitter that calls it needs no arm for tile values beyond a decline.

## Limits

- Tiling and partitioning are exact: a tiler that does not divide its mode is refused. No statement or lowering carries a bounds guard, and no thread is idled.
- No transpose of a value, no matrix multiply over tile values, and no `TiledMma` or `TiledCopy` object.
- `coord` and `thread` are linear numbers, the first mode's fastest, and are not range-checked: an element outside the allocation traps in the interpreter, one inside the allocation but outside the tile does not.
- `Recast` widens only a tile whose origin is a constant; a tile bound by a statement has a run-time origin, so it narrows.
- A tile is bound in the block of its uses or an enclosing one.
