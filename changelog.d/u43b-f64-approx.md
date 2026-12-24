kind: **BREAKING**: `approx` at f64 is admitted on `Div`, `Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2`
---
A `Qualified` node with `approx` over f64 operands now passes `check_kernel` and the plan gate (ROADMAP U43b) on `Div`, `Sqrt`,
`Rsqrt`, `Recip`, `Exp2` and `Log2`, round to nearest, with no `ftz` and no spelling hint. The oracle computes the exact function
and `numerics_f64::approx_within_f64` checks a device result (4 ulp; `Log2` also has a `2^-49` floor). An emitter's `qualified`
seam can now receive such a node at f64: spell a form inside the bound (the exact function is) or decline.

`unpopped-cpu-c` declines, by name, a kernel that applies a narrowing `float` math function to a `double` value when the kernel's
compute dtype is not F64.
Earlier versions printed the single-precision function (`sqrtf`, `fmaf`) for a double value in a non-F64 kernel.

`numerics_f64::eval_qualified_f64` now accepts `approx` on those operations instead of panicking.
