kind: **BREAKING**: `Stmt::BulkWait` gains `read` (TK 23)
---
`Stmt::BulkWait { pending }` becomes `BulkWait { pending, read }` (`read` defaults to false when read from serde). With `read` the wait ends when the older bulk groups have finished reading their `Shared` sources (`cp.async.bulk.wait_group.read`): the sources may be written again, the destinations stay in flight, and a wait without `read` is still owed before the kernel ends. It is a wait only; no bulk copy or store is added. The serial C emitter still declines the bulk statements by name. NVIDIA only. Verified by two tests in `tests/kernel_bulk_store.rs`, each with a control.

— lane: unpopped-leaves
