kind: a lambda without `-> T` returns a value (U19)
---
`unpopped-convert`: a value-returning lambda with no trailing return type declined. Its type is now deduced, as an `auto`
function's is, when every `return` is certain: literals, parameters, captured scalars and declared locals, with `+ - * / %`,
`& | ^` and shifts; anything else still declines. `auto` functions gain the declared locals too, scoped by block. Oracle
tests in `tests/kernel_body_auto_return.rs`.
