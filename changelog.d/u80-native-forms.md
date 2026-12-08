kind: `VectorOp::Select`, `VectorOp::Cast`, `VectorOp::BitcastPacked`
---
`Lowering::vector` is now offered lane-wise `Select` (scalar or per-lane condition), lane-wise `Cast` and `BitcastPacked`
(ROADMAP U80, #387); before, each declined whole when a seam was present. A seam that declines one still gets its
`Extract` lowered as scalar code. With no seam, a `Select` or `Cast` yielding a vector of a non-compute integer type now
declines rather than reaching the scalar `select`/`cast` seams. Tests check the operands and types each form is given.
