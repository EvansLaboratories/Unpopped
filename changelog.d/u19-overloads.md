kind: feat: call the overload whose pointer parameters match the arguments (U19)
---
A helper defined for more than one pointer type (`nonzero_atomic_inc(int32_t*)` and `(int64_t*)`) used to inline whichever definition came last. The walker now picks the overload whose pointer parameters have the pointee type of the argument given, prefers a plain function to a template of the same name, and declines when none fits or when more than one does (only pointer parameters are told apart). Tests: `tests/kernel_body_overloads.rs`.
