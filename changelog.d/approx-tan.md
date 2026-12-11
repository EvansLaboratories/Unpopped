kind: **BREAKING**: `QualOp::Tan`, an approximate tangent; `__tanf` lifts
---
`QualOp` is exhaustive, so `QualOp::Tan` is a breaking addition; `ApproxSpelling::Tanf` joins it. The C-family walker lifts
`__tanf(x)` as an `approx` tangent. Its ulp bound is reported as unknown; `numerics::approx_within` checks it with the
absolute tolerance `numerics::TAN_APPROX_ABS`, for an operand in `[-pi/4, pi/4]` only (this crate's tolerance, not a vendor
figure). `unpopped-cpu-c` declines it by name.
