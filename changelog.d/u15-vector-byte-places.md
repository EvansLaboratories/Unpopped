kind: vector `Load`/`Store` at a byte offset or through a pointer; two interpreter panics fixed (ROADMAP U15)
---
A `Load` into a packed local and a `Store` of a packed value now also take `Place::Raw`, `Place::AllocRaw` and
`Place::Ptr` (`*(float4*)(p + off)` in CUDA). It is one access: the byte position is a multiple of the whole vector's size
(`UnalignedVectorAccess`), and the whole vector is in range before any lane is written. `check_kernel` accepts more;
no type changed. A two-lane atomic still names an element (`Logical` or `Alloc`). `unpopped-cpu-c` declines the new forms
by name; another emitter that meets them must spell them or decline.

Fixed: the interpreter panicked (index out of bounds) on a `Place::Raw` access or a vector access of a callee's buffer
parameter bound to an allocation (`CallArg::Alloc`). Both now read and write the allocation. Any other access that has no
allocation form (an atomic at a `Raw` place, a `CopyAsync` from one) is a typed `Unsupported` trap. Verified:
`tests/kernel_vector_access.rs`, `tests/kernel_module_alloc.rs` and `unpopped-cpu-c`'s `kernel_packed_emit_agrees.rs`.
