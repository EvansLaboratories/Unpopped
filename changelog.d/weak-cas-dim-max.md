kind: **BREAKING**: `Stmt::AtomicCasWeak`; `DimExpr::max`
---
`Stmt::AtomicCasWeak` is a compare-and-exchange that may fail although the value matched (C++
`compare_exchange_weak`). It takes a `Bool` local, `stored`, because the value handed back cannot tell a spurious
failure from a success. The reference interpreter fails each thread's first execution of each such statement that would
have stored, so a kernel that does not retry is caught. `unpopped-cpu-c` declines it (it spells no `Bool` local). A new
`Stmt` variant breaks exhaustive matches, hence **BREAKING**. A separate failure memory order is not modelled.

`DimExpr::max` builds the larger of two extents from the existing nodes (no new node or wire tag), with the same range
as `DimExpr::min`.

Fixed in: 0.42.7 to 0.132.x.
