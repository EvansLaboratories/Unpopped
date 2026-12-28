kind: feat
---
The CUDA kernel-body lift deduces template parameters through a class-template parameter: a `vec_t<T, n>&` parameter taking a
`vec_t<float, 128>` deduces `T` and `n`, and the parameter binds to the argument's instance struct.
