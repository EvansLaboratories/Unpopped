kind: docs: a design note for the L2 cache policy value (ROADMAP U101 residue, proposal)
---
`docs/design-l2-policy.md` proposes an `L2Policy` value (a priority, a fraction-based policy, a range-based policy) in place of the bare `L2Eviction` on the tensor-map copies, the atomic and the access mark, with the fraction stored as `f32` bits, and lists the questions that need a ruling. Docs only; no code.
