kind: **BREAKING**: `Stmt::Tcgen05St`, storing from registers into tensor memory (CuTe 46, Triton 59)
---
- `Stmt::Tcgen05St { dst, col, count, src }` is `tcgen05.st.32x32b`: each thread writes `count` columns of its tensor-memory lane from its `Private` allocation, the reverse of `Tcgen05Ld`.
- The interpreter runs it; `unpopped-cpu-c` declines it. No emitter here lowers it.
