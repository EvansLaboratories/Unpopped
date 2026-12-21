kind: layout conversion between tiles as a recipe over a copy
---
`docs/design-layout-convert-recipe.md` states that a tile's layout is a property of its type and that converting between layouts is a copy between two tiles (`TileLoad` with `transpose`, or a `Load` and `Store` pair through two allocation layouts), and `tests/kernel_layout_convert_recipe.rs` checks a 4x4 transposing layout against the plain-layout control. The ROADMAP U119 row is recorded as not built (decided 2026-12-21). No statement, field or variant is added.
