kind: `HardwareCounter::SmCount`, the multiprocessor count (ThunderKittens 44)
---
A new `HardwareCounter` variant `SmCount`: a `U32` read of the number of streaming multiprocessors (PTX `%nsmid`), the same for every thread. It is a bare number: Unpopped derives no grid, slice or iteration count from it. The checker types it as `U32`; the reference interpreter and the serial C emitter refuse it by name, like the other counters. NVIDIA only. Verified by `tests/kernel_hardware_counters.rs`.

— lane: unpopped-leaves
