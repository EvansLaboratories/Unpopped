kind: `TileTy` and `TileDecl`, a tile value's type
---
`KernelFn::tiles` declares tile values: `TileDecl { name, ty: TileTy { elem, space, layout } }`. `check_kernel` refuses an empty or repeated name, a layout that reaches past an `I32` offset, and a space other than `Global`, `Shared`, `Private` or `Constant` (`KernelError::TileDecl`). Declarations only: no statement reads or writes a tile yet, and a kernel without tiles keeps its text and revision hash. Covered by `tests/kernel_tile_ty.rs`.
