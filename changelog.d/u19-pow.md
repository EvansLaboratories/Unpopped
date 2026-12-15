kind: C-family `pow` lifts
---
`unpopped::lift::binary_fn` maps `pow` as well as `powf` to `BinaryOp::Pow`, so a kernel body calling `pow(double, double)` lifts (it declined before). Verified by `kernel_body_binary_libm_bitcasts::pow_lifts_in_both_spellings_for_float_and_double`.
