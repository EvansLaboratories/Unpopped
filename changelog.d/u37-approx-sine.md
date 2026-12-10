kind: **BREAKING**: `QualOp::Sin`, an approximate sine; `__sinf` lifts
---
`QualOp` gains the variant `Sin` (the enum is exhaustive, so a `match` on it needs the new arm) and `ApproxSpelling` gains
`Sinf`. The C-family kernel-body walker lifts `__sinf(x)` as an `approx` sine that records its spelling. `ulp_bound` reports
an approximate sine as unknown. `approx_within` checks it with the absolute tolerance `numerics::SIN_APPROX_ABS`, for an
operand in `[-pi, pi]` only; that is this crate's tolerance, not a vendor figure. `unpopped-cpu-c` declines it by name.
