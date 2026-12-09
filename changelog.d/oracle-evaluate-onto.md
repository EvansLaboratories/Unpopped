kind: `oracle::evaluate_onto`, the oracle over a pre-filled destination (E11)
---
Added `oracle::evaluate_onto(plan, operands, inputs, params, outputs)`: `evaluate` for an elementwise plan, writing into
the caller's output buffers instead of zeroed ones. A gather's `OobPolicy::Skip` now shows as the kept value and
`ZeroFill` as zero; a scatter keeps the cells it does not target and combines into the ones it does. `evaluate` is
unchanged. Verified by `tests/oracle_evaluate_onto.rs`.
