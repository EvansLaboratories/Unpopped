kind: three-lane `Pack` values
---
`Pack` now takes three scalar lanes, typed `Ty::Packed(elem, 3)` (Slang union row 35); it was refused with `BadLanes`.
`BitcastPacked` still refuses three lanes. An emitter that matches on a packed lane count can now see 3.
`tests/kernel_vector_idioms.rs` runs a three-lane sum, `dot`, `cross` and a 3x3 matrix product from existing nodes on
the oracle.
