kind: constant arrays at file scope lift
---
`unpopped-convert`: a `const` or `constexpr` array at file or namespace scope, with an initialiser list and an explicit size, is readable in the kernel and in its functions. Expected values are MSVC's (`tests/kernel_body_global_arrays.rs`).
