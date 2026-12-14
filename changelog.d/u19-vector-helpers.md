kind: helpers with statements that return vectors (`unpopped-convert`)
---
The C-family walker inlines a helper that returns a vector and has more than one `return e;`: statements before it, loops,
branches and early returns, with one result local per lane. A pointer-to-vector parameter (`float2* scratch`) binds to a
pointer of the same vector type; another element type or lane count declines by name. Before this, both declined as
"the type `float2`". Verified on the oracle, including a block sum of vectors in shared memory.
