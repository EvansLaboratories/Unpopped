kind: floating-literal macros lift
---
`unpopped-convert`: `#define EPS 1e-6f` (also signed or parenthesised) is replaced where it is used, as the C preprocessor does. Expected values are MSVC's (`tests/kernel_body_float_macros.rs`).
