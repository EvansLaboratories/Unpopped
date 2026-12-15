kind: added
---
A `static_cast<T>(x)` in a counted `for` loop's bound or step lifts: it is a conversion of `x`, checked as `x` is, not a function call. A loop whose bound or step calls a function, or casts a variable the loop assigns, is still refused. Verified by `tests/kernel_body_loop_cast_step.rs`.
