kind: feat: lift a function template called without `<...>` when a pointer argument fixes its type (U19)
---
A `typename` parameter that a `T*` argument names is bound to that pointee (`float`, `double`, `int`, `unsigned int`). It declines when C++ would call an explicit specialisation or another function of the name, or when the body names the parameter in a template argument list. No census re-run. Tests: `tests/kernel_body_deduced_template.rs`.
