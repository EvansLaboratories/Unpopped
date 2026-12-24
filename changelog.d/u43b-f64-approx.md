kind: **BREAKING**: `approx` at f64 is admitted on `Div`, `Sqrt`, `Rsqrt`, `Recip`, `Exp2` and `Log2`
---
A `Qualified` node with `approx` over f64 operands now passes `check_kernel` and the plan gate (ROADMAP U43b) on `Div`, `Sqrt`,
`Rsqrt`, `Recip`, `Exp2` and `Log2`, round to nearest, with no `ftz` and no spelling hint. The oracle computes the exact function
and `numerics_f64::approx_within_f64` checks a device result (4 ulp; `Log2` also has a `2^-49` floor). An emitter's `qualified`
seam can now receive such a node at f64: spell a form inside the bound (the exact function is) or decline.

Fixed: `unpopped-cpu-c` printed the `float` form of a math function (`sqrtf`, `fmaf`, `powf`) for a `double` value in a kernel
whose compute dtype was not F64, narrowing it. It now declines that kernel by name.

`numerics_f64::eval_qualified_f64` now accepts `approx` on those operations instead of panicking.
