kind: **BREAKING**: an elementwise lift of a 2-D or 3-D dispatch requires a linear store index
---
`unpopped-convert`: in a 2-D or 3-D dispatch `lift_elementwise`, `lift_elementwise_with` and `lift_elementwise_multi` accept the
store index when it is the linear id (`get_linear_id()`, `get_global_linear_id()`), the 2-D row-major form `id0 * extent1 + id1`
with the dispatch range's own second extent, or the whole id (`out[id]`). Every other index declines as `Unrecognized`. An index
bound from a work-group-local id declines also when it reaches the index through other names.
Verified by `tests/elementwise_dispatch_index.rs`.
