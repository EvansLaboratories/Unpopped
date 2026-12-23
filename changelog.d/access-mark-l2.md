kind: `AccessMark::L2`, an L2 eviction priority on a marked load or store
---
A new variant of the non-exhaustive `AccessMark`: `L2(L2Eviction)`, a program-supplied L2 eviction priority on a `MarkedLoad` or `MarkedStore` of a buffer element. It is a hint that changes no value; it is carried alone (not with a cache operator or an L1 priority) and a `MarkedMaskedLoad` does not take it. Only an NVIDIA emitter lowers it; the interpreter and `unpopped-cpu-c` refuse the statement by name. ROADMAP U102 notes it.
