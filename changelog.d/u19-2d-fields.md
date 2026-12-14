kind: two-dimensional struct fields, and row arithmetic declines
---
`unpopped-convert`: a struct field `T name[N][M]` lifts. Arithmetic on the name of a multi-dimensional array, which C steps by whole rows, now declines; it had stepped by one element (`tests/kernel_body_nd_arrays_stepping.rs`).
