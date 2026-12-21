kind: **BREAKING** `Stmt::SurfaceStore`, a store to a surface with a boundary mode
---
A new `Stmt` variant `SurfaceStore { buffer, coords, layer, value, boundary }` with `SurfaceBoundary::{Trap, Clamp, Zero}`: it writes one, two or four elements of a writable buffer parameter of rank 1 to 3 at integer coordinates (a layer counts as the first dimension). Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse it by name. Code that matches `Stmt` exhaustively must add the arm. ROADMAP U21 notes the statement.
