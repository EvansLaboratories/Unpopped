kind: **BREAKING**: complex element lanes in kernels; unsupported complex nodes are refused (ThunderKittens 8)
---
- In a kernel body `BitcastPacked(z, F32, 2)` reads a `Complex64` as its `(re, im)` lanes (`F64` for `Complex128`), and `Bitcast` of a two-lane `Pack` builds one, so real part, imaginary part, conjugate and negation can be written.
- `check_kernel` now refuses a `Unary`, `Binary`, `Fma` or `Qualified` node with a complex operand, and a `Select` with a complex condition, with the new `TypeError::ComplexOperation`. The interpreter has no result for any of them.
