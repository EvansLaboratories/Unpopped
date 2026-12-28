kind: a kernel may assign its by-value scalar parameters (U19)
---
`unpopped-convert`: `n = 4`, `n += 2` or `n++` on a by-value scalar parameter of the kernel declined as "an assignment to the
parameter". The body now reads and writes a local that starts as the argument, as C++ does; the parameter keeps its position,
and a value the caller bound with `with_param_value` can be assigned the same way. A `bool` parameter stays a `bool`. Oracle
tests in `tests/kernel_body_param_assign.rs` (each failed before the change).
