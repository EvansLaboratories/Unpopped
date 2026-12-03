kind: a `Qualified` rounding mode at F16 and BF16 (U43b)
---
`check_kernel` and the oracle take `Add`, `Sub`, `Mul`, `Div`, `Fma` and `Sqrt` under a rounding mode at F16 and BF16 (`numerics_f64::eval_qualified_half`), which were refused before. `ftz` and `approx` stay refused, and cpu_c declines them by name. A plan now admits a rounding mode at F64, F16 and BF16 compute (it refused every qualifier outside f32/f32s); a half `Fma` stays out of a plan.
