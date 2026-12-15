kind: **BREAKING**: `Stmt::PrefetchBulk`, the 1-D bulk prefetch into L2 (CUDA 9, Mojo 33)
---
A new `Stmt` variant `PrefetchBulk { src, elems }`: `cp.async.bulk.prefetch.L2.global`, a hint to bring consecutive elements of a global buffer into L2, with no tensor map (`PrefetchTensor` is the tile form). The checker needs a readable global buffer place and a size that is a multiple of 16 bytes. It changes no value and is never a fault, so the reference interpreter and the serial C emitter run it as nothing; emitters for other manufacturers decline it by name. Verified by a fixture, `tests/kernel_prefetch_bulk.rs` and `unpopped-cpu-c/tests/kernel_prefetch_bulk_ignored.rs`.

— lane: unpopped-leaves
