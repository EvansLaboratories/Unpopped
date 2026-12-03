kind: a `const T&` parameter bound to a value in memory aliases it
---
The kernel-body walker binds a `const T&` parameter of an inlined function to the memory element (`a[i]`, `*p`, a vector
read through a pointer) or struct member it is given: every read of the name sees the current value, and the index is the
one evaluated at the call, as C++ does (ROADMAP U19). Verified by oracle runs in `kernel_body_const_ref_element.rs`.
