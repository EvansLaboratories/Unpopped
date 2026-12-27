kind: **BREAKING**: `Stmt::Prefetch`, the prefetch of one global element at L1 or L2 (ROADMAP U101)
---
A new `Stmt` variant: `Prefetch { src, level }` with `PrefetchLevel::{L1, L2, L2EvictLast, L2EvictNormal}` (PTX ISA 9.5 9.7.10.16). A hint: the checker admits a readable global buffer element, the interpreter and cpu-c run it as nothing, and NVIDIA emitters lower it. A downstream `match` over `Stmt` needs an arm. `tests/kernel_prefetch.rs` has each rule beside the form that breaks it; a seeded mutant that drops the readable-buffer check fails it.
