kind: test: conformance round 21 (mutation pass over the bulk copies into another block or peer, U94)
---
Conformance round 21: the checker and effects of `Stmt::CopyBulkReduce` and `Stmt::CopyBulkCluster` (U94, #707). 36 seeded mutants: all killed. Eight survived the existing tests and are killed by the new `kernel_bulk_peer_effects_and_edges.rs`: `AddFtz` accepted as a reduction in the global table, a reduction into a peer device's write-only buffer accepted, a cluster copy's source taken from any space but Global (a Private or Constant allocation), and five wrong `effects` for the two statements (a reducing copy's destination as a plain write, a plain cluster copy's destination as a read-modify-write, the completion barrier word as a plain write, the cluster copy's source unread, and its `ordering` flag dropped). The new tests assert the exact read, write and atomic sets.

Method: own sequential mutation script (not cargo-mutants), jobs=1, default per-worktree target dir.
