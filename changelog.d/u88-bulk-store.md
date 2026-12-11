kind: **BREAKING**: `Stmt::CopyBulkStore`, `BulkCommit` and `BulkWait`, a bulk copy from shared to global memory
---
ROADMAP U88. `Stmt::CopyBulkStore { dst, src, elems }` is `cp.async.bulk.global.shared::cta.bulk_group`: one thread
copies a multiple of 16 bytes from `Shared` to a global buffer. `Stmt::BulkCommit` closes the thread's open copies into
a group and `Stmt::BulkWait { pending }` waits for the older groups; these groups are separate from the `cp.async` ones.
The launch interpreter runs all three and traps an access to a destination before the wait
(`KernelTrap::BulkStoreRace`, new), a store to a source before the wait, a missing proxy fence on either side, and a
copy never waited for. `unpopped-cpu-c` refuses them. The `.read` form of the wait is not modelled. Breaking:
`Stmt` has three new variants.
