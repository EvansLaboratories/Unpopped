kind: feat: cache operators and L1 eviction priorities on marked loads and stores (U102)
---
* `AccessMark::Cache(CacheOperator)`: `.ca`, `.cg`, `.cs`, `.lu`, `.cv` on a `MarkedLoad`; `.wb`, `.cg`, `.cs`, `.wt` on a
  `MarkedStore`. On a buffer element.
* `AccessMark::Evict(L1Eviction)`: an L1 eviction priority on either.

Both are hints. As with every marked access, only an NVIDIA emitter lowers them.
