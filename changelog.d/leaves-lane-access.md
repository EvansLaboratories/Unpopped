kind: **BREAKING**: `Stmt::LoadLanes` and `Stmt::StoreLanes`, masked and strided lane accesses
---
A packed local is loaded from, or stored to, elements `stride` apart along the last index, with an optional mask (and, for a load, a fill), all packed locals. A lane the mask leaves out is not touched. `KernelFn::resolve_aggregates` rewrites each into one scalar access per lane, which the interpreter and cpu-c run; no wider access is implied. (Mojo 55)
