kind: **BREAKING**: `Numerics::max_ulp`, a stated accuracy bound on a qualified node (ROADMAP U91)
---
`Numerics` gains `max_ulp: Option<NonZeroU32>`, the accuracy the source states for the node's result in whole ULPs. A struct
literal of `Numerics` without `..Numerics::default()` no longer compiles. The bound is stored, not combined:
`contract::ulp_bound` reports a body holding one as unknown, and the oracle is unaffected. Lowering passes it through for the
correctly rounded operations (`QualOp::meets_stated_ulp`) and declines it on every other node. A document without the field
loads with `None`. Verified by `tests/numerics_stated_ulp.rs`.
