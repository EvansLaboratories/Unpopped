# unpopped-autodiff

Forward-mode automatic differentiation for [Unpopped](https://github.com/EvansLaboratories/Unpopped) kernels.

`forward(&kernel, &wrt)` returns a kernel that computes what the original computes and, beside it, the directional
derivative with respect to the parameters listed in `wrt`. The result has one extra parameter for each entry of `wrt`,
appended in that order: a tangent buffer (same element type, role and rank) or a tangent scalar. The caller fills the
input tangents (the direction) and reads the output tangents.

## What is covered

- `F32` and `F64` kernels whose floating-point locals and buffers all have the kernel's compute type.
- `Let`, `Assign`, `Load`, `Store`, the masked load and store, `If`, `For`, `While`, and statements that carry no
  value (barriers, fences, `Break`, `Continue`, `Return`, traps, prints, hints). Aggregates are resolved first.
- Arithmetic, `Fma`, `Select`, `Max`, `Min`, `Pow`, conversions from integers, and the smooth unary functions.
  Piecewise-constant functions have derivative zero.

Anything else is refused by name with `AutodiffError`; no derivative is silently dropped. Every read-write
floating-point buffer must be listed in `wrt`, because a value stored there and read back would lose its tangent.

Reverse mode is not built.

## Preconditions

Each tangent buffer must be distinct storage from every other argument. At a point where a function is not
differentiable (the kink of `abs` or `relu`, a tie of `max`) the result is one of the one-sided derivatives or zero.
