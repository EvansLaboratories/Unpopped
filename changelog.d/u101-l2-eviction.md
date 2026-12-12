kind: **BREAKING**: an optional L2 eviction priority on the tensor-map copy, prefetch and store (`L2Eviction`)
---
ROADMAP U101. `Stmt::CopyTensor`, `Stmt::PrefetchTensor` and `Stmt::CopyTensorStore` gain the field
`l2: Option<L2Eviction>` (`Normal`, `Unchanged`, `First`, `Last`). It is a performance hint and changes no value;
`None`, the default for serialized statements that lack it, asks for nothing. An NVIDIA emitter builds it with
`createpolicy.fractional` at fraction 1.0 and passes it as the `cache_policy` operand. The interpreter and
`unpopped-cpu-c` refuse all three statements by name, as before. No emitter here lowers it.

Breaking: a struct literal or an exhaustive field pattern over any of the three variants must name `l2`.

Not modelled: the range-based policy, a fraction below 1.0, a chosen secondary priority and the policy converted from
a CUDA access property.

Verified: the checker admits every priority on each of the three statements; a priority survives serialization and a
statement without the field still loads.
