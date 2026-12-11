kind: feat!: a store into another block that completes on its mbarrier, and an arrival after asynchronous copies (U92)
---
Breaking: `Stmt` gains two variants.

* `Stmt::StoreAsyncCluster`: one element stored into another block's `Shared` memory (`st.async`), or combined into it
  (`red.async`), completing its size in bytes on an `mbarrier` of that block.
* `Stmt::AsyncCopyArrive`: this block's `mbarrier` receives an arrival once the thread's earlier asynchronous copies
  have landed (`cp.async.mbarrier.arrive`).

Only an NVIDIA emitter lowers these. The interpreter and `unpopped-cpu-c` refuse them by name.
