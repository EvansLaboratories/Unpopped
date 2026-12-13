kind: arrays sized by their initialiser; `sizeof` in loop bounds
---
`unpopped-convert`: a one-dimensional `T a[] = {..}` lifts, in a function or at file scope, and a loop bound may use `sizeof`, as in `sizeof(a) / sizeof(a[0])`. Expected values are MSVC's (`tests/kernel_body_unsized_arrays.rs`).
