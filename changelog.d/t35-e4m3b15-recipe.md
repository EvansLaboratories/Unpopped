kind: test: `float8e4b15` storage, cast and compute as recipes (union row Triton 35)
---
`tests/kernel_e4m3b15_recipes.rs`: the bytes of the reserved `f8e4m3b15` element (KISS-CLASSIFY-6.1-0021) in a `u8` buffer,
read into `f32`, computed on and written back with ties to even and saturation at 1.875, against a reference written in the
test, with a mutant for each. The element stays reserved: no IR, vocabulary or emitter change.
