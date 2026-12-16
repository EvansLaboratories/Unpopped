kind: feat: a value read through a union of scalars of one size lifts as a bit cast (U19)
---
`U<A, B>{ .a = v }.b` over a union whose members are scalars of one size is the bits of `v` read as `b`, so the `reinterpret_as_uint` and `reinterpret_as_fp` helpers lift, deduced or explicit. A union variable, unequal sizes and non-scalar members still decline by name. A class or union template's argument list in a function body no longer stops deduction of the function template (only function-template argument lists name specialisations).
