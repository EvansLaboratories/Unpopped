kind: **BREAKING**: `Stmt::AtomicCasWeak` gains a `failure` order (Mojo 61)
---
`Stmt::AtomicCasWeak` now carries a second memory order, `failure`: the order of the load when the exchange does not store (a mismatch or a spurious failure), as C++ `compare_exchange_weak` has two. The checker admits `Relaxed`, `Acquire` or `SeqCst` for it; a failed exchange stores nothing, so it cannot release. The reference interpreter applies `order` when it stores and `failure` when it does not, so a failed exchange acquires only if `failure` does (test `the_failure_order_decides_what_a_failed_exchange_acquires`). Code that builds the statement adds `failure`; `Relaxed` keeps the old release-and-acquire-free failure path, but note the old single `order` also acquired on failure. NVIDIA only; the serial C emitter still declines the statement by name.

— lane: unpopped-leaves
