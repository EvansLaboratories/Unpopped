kind: a local array of vectors takes an initialiser list
---
`const __half2 p[3] = {a, b, c};` declined; each element is now read as a vector value and stored lane by lane, and elements past
the list are zero (ROADMAP U19; `tests/kernel_body_vector_arrays.rs`). A list of scalars for a vector array still declines.
