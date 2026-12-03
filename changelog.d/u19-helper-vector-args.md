kind: vector parameters of inlined helpers lift; fix: a `const T&` argument aliases the caller's local (U19)
---
**Fix.** `unpopped_convert::lift_kernel*` inlined a `const T&` parameter as a copy taken at the call. C++ names the caller's variable, so `g(v, v)` with `(const float& a, float& b)` lifted a kernel that read the old `v` after `b = 7` (1.5 where C++ gives 7), with no decline. A plain local of the parameter's type is now aliased; any other argument still binds a temporary, which is a copy. **Not covered:** a `const T&` bound to a memory element (`x[i]`) is still read at the call, so a callee that writes that element through another name and then reads the reference sees the old value.

A vector parameter of an inlined helper (`float2 v`, `float2& v`, `const float2& v`, through typedefs such as `dfloat2`) now lifts; it declined as "the type `float2`" (`tests/kernel_body_helper_vector_args.rs`, launch oracle).
