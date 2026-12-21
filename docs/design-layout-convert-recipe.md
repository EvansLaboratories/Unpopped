# Layout as a tile property, and conversion as a copy (recipe)

Status: a recipe over statements that exist; no new statement. ROADMAP: union rows ThunderKittens 2 and 38 (a tile's layout, `swap_layout`, `convert`, `transpose`).

**Layout is already a property of the tile value.** `TileTy::layout` (the tile value's type, ROADMAP T3) is the map from a tile's logical index to its offset, and `AllocDecl::layout` does the same for an allocation. Two tiles with the same element type and shape but different layouts are different tile types.

**Conversion is a copy between two such tiles.** A layout is only the map from logical index to storage, so storing logical element `i` of the source into logical element `i` of a destination whose layout is the transpose (or any other permutation) puts the data in the other storage order while every logical read of either tile still returns the same values. Spelled with the statements that exist:

- a global-to-tile conversion is `Stmt::TileLoad` with `transpose: true`;
- a shared-to-shared conversion is one `Load` and one `Store` per element through two `Place::Alloc` places of the two layouts, with a `Barrier` between the stores and the reads of the other tile;
- a read of the storage order itself is `Place::AllocRaw`.

`tests/kernel_layout_convert_recipe.rs` stores a 4x4 tile through the transposing layout `(4,4):(4,1)` and reads the storage order back through `AllocRaw`; the plain layout is the control.

What this does not add: a `swap_layout` or `convert` statement, a layout-conversion hardware instruction, or a run-time layout chosen from a tensor's size. A target with a native layout-conversion instruction would be a lowering of the copy above, not a new IR form.
