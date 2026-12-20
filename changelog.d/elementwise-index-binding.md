kind: **BREAKING**: an elementwise lift declines an index bound only from a work-group-local id
---
`lift_elementwise` and `lift_elementwise_multi` decline by name (`LiftError::Unrecognized`) a kernel whose subscript index is bound, in one declaration, only from an id that is local to a work-group or thread block (`get_local_id`, `threadIdx` without a block id, `SV_GroupThreadID` and the like). An index bound from the global id, or from a block id combined with a thread id, lifts. Covered by `tests/elementwise_index_binding.rs`.
