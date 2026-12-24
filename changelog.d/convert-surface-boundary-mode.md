kind: the C-family walker lifts a surface write with a boundary-mode argument
---
`surf1Dwrite`, `surf2Dwrite` and `surf3Dwrite` with `cudaBoundaryModeTrap`, `cudaBoundaryModeClamp` or `cudaBoundaryModeZero` lift to
`Stmt::SurfaceStore` (ROADMAP U21). `x` is written as `i * sizeof(T)`. The reference interpreter refuses the statement and only an
NVIDIA emitter lowers it. A write with no mode is unchanged.
