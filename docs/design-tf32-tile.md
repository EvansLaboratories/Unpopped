# TF32 as a tile element (ROADMAP U73, design note)

## Need

`wmma` has a `tf32` form (`m16n16k8`, `f32.tf32.tf32.f32`, PTX ISA 9.5 section 9.7.16.4, fragments p. 518 on). A tile's
element type cannot say it: there is no TF32 `ElementKind` (PM ruling Q5), and `TileMma` over `F32` tiles uses all 23
mantissa bits.

## Decision: a flag on the tile's shape

`TileShape` gets `tf32: bool` (`#[serde(default)]`, not written when false), set by a constructor,
`AllocDecl::tf32_tile(name, rows, cols)` (a builder on a non-tile allocation would drop the flag silently). `TileShape` is `#[non_exhaustive]`, so this is additive. It follows `MmaAtom`'s
`tf32_inputs`: an `F32` container, and a compute rule at the multiply.

Rejected:

* **A new `ElementKind`**: against ruling Q5, and breaking for every exhaustive match.
* **A field on `Stmt::TileMma`**: breaking, since the variant's fields are matched by name. It would also let one tile be
  read as TF32 by one statement and as `F32` by another, which `wmma`'s load types do not do.

## Rules (`check_kernel`)

* The flag needs element type `F32`.
* A `TileMma`'s A and B are both flagged or both not.
* A flagged A and B need an `F32` C and D.
* A flagged tile is never a `TileMma`'s C or D (there is no TF32 accumulator).

## Oracle

`TileLoad`, `TileFill` and `TileStore` move the `F32` value unchanged. `TileMma` rounds each A and B element with the
atom path's `tf32()` (10 explicit mantissa bits, ties away from zero, `cvt.rna.tf32.f32`) before the exact products.
The ROADMAP row says "truncated"; the atom contract it points to **rounds**, and the tile follows the atom.

## Tests (red first)

An input pair where full-precision, truncating and rounding multiplies give three different answers; each refusal above
with an admitted control; the `m16n16k8` shape against a hand product.

## Scope

No shape table (shapes stay checked against each other, as for every tile). `unpopped-cpu-c` keeps declining tiles.
Patent text: the one on `Stmt::TileLoad`; no new mechanism beyond the shipped atom flag, and that is a finding, not
advice.

— lane: unpopped-mma
