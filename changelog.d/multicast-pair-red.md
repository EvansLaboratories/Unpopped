kind: a two-lane `F16`/`Bf16` `Add` on a `Place::Multicast` (`multimem.red.f16x2`, additive)
---
`check_kernel` now admits an `AtomicRmw` `Add` of a two-lane `F16` or `Bf16` value on a `Place::Multicast`, and the launch
interpreter adds each lane, rounded once, into the pair of every device's copy; the pair is aligned to two elements.
`unpopped-cpu-c` declines such a kernel: it does not compute on packed `F16`/`Bf16` locals. ROADMAP U12b. No patent search or read was
done for it.
Test: `tests/kernel_atomic_half.rs`.
