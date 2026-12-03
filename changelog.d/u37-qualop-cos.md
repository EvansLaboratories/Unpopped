kind: **BREAKING**: `QualOp::Cos`; the walker lifts `__cosf`
---
`QualOp` (exhaustive) gains `Cos` and `ApproxSpelling` gains `Cosf`: the kernel-body walker lifts `__cosf(x)` as an `approx`
`Qualified` cosine (ROADMAP U37). The bound is `numerics::COS_APPROX_ABS`, absolute 2^-21.41 for an operand in `[-pi, pi]`,
as the CUDA C++ Programming Guide states it for `__cosf` (5.6.9.2; "not guaranteed"); outside that interval nothing is
promised. `unpopped-cpu-c` declines a `Qualified(Cos, ..)` by name. A match on `QualOp` needs the new arm.
