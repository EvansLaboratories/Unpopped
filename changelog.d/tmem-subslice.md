kind: tests: a sub-range of a tensor-memory allocation is the allocation at a column offset
---
`tests/kernel_tcgen05_subslice.rs` writes a two-column and a one-column sub-range of a tensor-memory lane through `Stmt::Tcgen05St` at integer column offsets and reads the whole lane back, comparing with a hand-written array; a mutant that moves the offset by one column differs. No new statement.
