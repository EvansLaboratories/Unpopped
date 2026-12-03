kind: a vector local without an initializer lifts (U19)
---
`float4 v;` (also `float2`, `int4`, `uint2`, `half2` and the other vector types the walker takes) now lifts in `unpopped_convert::lift_kernel*`, every lane starting at zero, as an uninitialised scalar and struct field already do (C leaves it indeterminate; reading a lane before writing it is undefined there). It was declined unless the address of the vector was taken. Tested on the launch oracle (`tests/kernel_body_uninit_vectors.rs`: lane writes, untouched lanes, redeclaration in a loop body, integer and half vectors).
