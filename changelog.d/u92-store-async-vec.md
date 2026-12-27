kind: feat: the `.v2`, `.v4` and `.b128` forms of `Stmt::StoreAsyncCluster` (ROADMAP U92)
---
`StoreAsyncCluster` takes a packed value of the destination's element type: two lanes of a 32- or 64-bit element, four of a 32-bit element, or any lanes that make 128 bits (PTX ISA 9.5 9.7.10.12). A combine has no vector form and is refused. Checker only; the interpreter and the other emitters refuse it by name. `tests/kernel_store_async_cluster_vec.rs` has each admitted shape beside the one that breaks the rule; two seeded mutants (a `.v4` of 64-bit lanes, a vector combine) fail it.
