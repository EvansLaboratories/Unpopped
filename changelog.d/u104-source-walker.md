kind: `unpopped-convert` lifts C pointer arrays and 64-bit pointer/integer conversions
---
C source with a local array of pointers (`T* a[N];`, `a[i] = p;`, a pointer read back from `a[i]`) and with conversions through a 64-bit integer (`(uintptr_t)p`, `(T*)x`) now lifts to the pointer arrays and conversions of 0.119.0; `uintptr_t` is read as `uint64_t`. Such pointers are in the `Generic` space, so only an emitter that takes `Generic` pointers lowers them. Verified by running the lifted kernels in the interpreter (`tests/kernel_body_pointer_values.rs`). ROADMAP U104.
