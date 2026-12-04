kind: tests: pointer-array GEMM over `Place::Raw` and a tree-epilogue GEMM conformance kernel (U9, U9c)
---
- Test: a pointer-array (batched) GEMM over `Place::Raw` byte offsets (shuffled, gapped, shared operand), and a GEMM with a
  tree-shaped epilogue (two broadcasts, a shared node with two roots, two reductions), each against a host reference with
  value-failing mutants (ROADMAP U9, U9c).
