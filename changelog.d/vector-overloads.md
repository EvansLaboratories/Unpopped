kind: a helper overloaded on vector types is picked by the vector argument
---
The kernel-body walker typed a vector argument (`x[0]` of a `__half2*`, a `float4` local) as nothing, so a helper with overloads
on vector types (`hadd2(__half2, __half2)` beside `hadd2(__nv_bfloat162, __nv_bfloat162)`) declined with `no overload fits the
arguments`. The argument now has its element type and lane count, and only a parameter written with a vector type of that shape
takes it (ROADMAP U19; `tests/kernel_body_vector_overloads.rs`).
