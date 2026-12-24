kind: Tests: the portable-C refusal of an early `Return` in a kernel with a barrier or collective (U41)
---
`unpopped-cpu-c` already refused such a kernel by name; `tests/kernel_return_with_barrier_refused.rs` pins it for a block barrier and a subgroup collective, on kernels `check_kernel` admits, with the same kernel without the `Return` as the control. ROADMAP U41 records it as this emitter's decision.
