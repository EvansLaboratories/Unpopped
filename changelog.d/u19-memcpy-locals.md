kind: `memcpy` between two scalar locals
---
`unpopped-convert`: `memcpy(&x, &y, sizeof(y))` of two scalar locals of one size lifts as a bit reinterpretation (`tests/kernel_body_memcpy_locals.rs`).
