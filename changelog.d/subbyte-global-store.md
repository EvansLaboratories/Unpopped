kind: **BREAKING**: a `Store` of an `F4E2M1` or `B1` element outside a `Private` allocation is refused (U9b)
---
The rule that refuses a sub-byte `Store` to shared or global memory (a read-modify-write of a byte two threads share) tested
only `I4`/`U4`, so `check_kernel` accepted the same store of `F4E2M1` and `B1`. All four are now refused with the same
`KernelError::TypeMismatch`; `Private` allocations are unchanged. Test: `tests/kernel_subbyte_global_store.rs`.
