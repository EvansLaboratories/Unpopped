kind: test: a GEMM epilogue that keeps the top two of each row (CUTLASS 38)
---
`tests/kernel_gemm_topk.rs` runs a kernel-layer GEMM whose epilogue keeps the two largest values of each output row with their column indices, ties to the lower column. The reference sorts each row; two mutants (a tie won by the later column, a new best that does not demote the old one) fail by value or index. No new IR.

— lane: unpopped-leaves
