kind: vector parameters of inlined helpers lift; `const T&` of a local binds that local (U19)
---
In `unpopped_convert::lift_kernel*`, a `const T&` parameter of an inlined helper binds the caller's local when the argument is a plain local of `T`; any other argument binds a temporary (a `const T&` of a memory element holds the value at the call).

A vector parameter of an inlined helper (`float2 v`, `float2& v`, `const float2& v`, through typedefs such as `dfloat2`) now lifts; it declined as "the type `float2`" (`tests/kernel_body_helper_vector_args.rs`, launch oracle).
