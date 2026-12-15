kind: **BREAKING**: `Stmt::Tcgen05Fence`, `tcgen05.fence::before_thread_sync` and `::after_thread_sync` (CUDA 24, CuTe 53)
---
A new `Stmt` variant `Tcgen05Fence { after }`: an ordering statement between a thread's asynchronous tcgen05 operations and its thread synchronization. It takes no count and waits for nothing. The checker needs a warp-multiple launch, the oracle treats it as an ordering edge that changes no state and traps nothing, and the serial C emitter declines it by name. NVIDIA only; other emitters decline it. Verified by a fixture and by `tests/kernel_tcgen05_fence.rs`.

— lane: unpopped-leaves
