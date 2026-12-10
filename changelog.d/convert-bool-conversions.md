kind: convert: a conversion to C `bool` is `!= 0` on every route
---
`unpopped-convert`'s kernel-body walker holds a `bool` as a byte and normalised it to 0 or 1 only in a `bool b = e;`
declaration. Everywhere else the value was **truncated to the low byte, silently**: with `n = 256`, `(bool)n`,
`static_cast<bool>(n)`, `bool(n)`, `b = n`, `b += n`, an alias of `bool`, a `bool` helper parameter or return value, a
`bool` struct field or array element, and a store through a `bool*` all gave 0 where C gives 1; a `bool` template
argument given as a number kept the number. Also affected: a constant index such as `s.v[(bool)5]`, which picked the
wrong element. All of these now give 1 for any non-zero value. Lifted kernels that convert to `bool` change shape (a
comparison before the byte cast). Verified by oracle runs in `tests/kernel_body_bool_conversions.rs` (zero stays false
as the control) and `tests/kernel_body_param_index_fold.rs`. Not covered: a store through a pointer computed from a
`bool*` (a byte-offset place), and a `bool` template argument written as an expression rather than a literal.
