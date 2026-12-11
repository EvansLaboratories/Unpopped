kind: `unpopped-convert`: `if constexpr` over the source's own constants lifts only the taken arm
---
`lift_kernel` and its variants now evaluate the condition of an `if constexpr` when it is made of the source's own
constants (literals, `constexpr` and `const` constants, `sizeof`, arithmetic and comparisons over them), and lift only
the arm it chooses, so an untaken arm that cannot be lifted no longer declines the kernel. Both arms are lifted, as
before, for a plain `if`, for a condition that is not such a constant, and when the `LiftContext` supplies template
arguments, macros or struct layouts.

Checked under the interpreter, with an untaken arm that cannot be lifted.
