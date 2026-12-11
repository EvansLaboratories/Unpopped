kind: **BREAKING**: `unpopped-autodiff`, reverse mode of launched kernels
---
`reverse` and `reverse_module` now differentiate a launched kernel. Many threads may read one input element or the same
scalar, so every gradient is added with a relaxed atomic add: the order of the additions is unspecified, a float
scalar's gradient buffer is read-write and its gradient is added to what is there, and a gradient that is `F16` or `Bf16`
is refused. Barriers, collectives and atomics in the differentiated kernel stay refused. A kernel that was refused
before is now accepted, and a launched kernel is the only case whose parameter roles differ.

Also fixed: the interpreter refused a float atomic add whose operand was computed (not loaded) with "a non-integer
atomic operand".

Checked by running the results: reverse mode is the transpose of forward mode for kernels whose threads share an input
element and a scalar, in `F32` and `F64`, with and without a loop in each thread, and one gradient is checked against
the sum written by hand.
