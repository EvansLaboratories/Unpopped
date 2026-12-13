kind: a template type is deduced from scalar arguments
---
`unpopped-convert`: a function template called without `<...>` deduces its type from a `T` or `T&` argument that is a name or a literal of type `int`, `unsigned`, `float` or `double`. Anything computed, `bool` or narrower still declines. Verified on the launch oracle (`tests/kernel_body_scalar_deduction.rs`).
