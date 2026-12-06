kind: a lane-wise operator over BitcastPacked values runs in cpu-c and the oracle (U15)
---
`unpopped-cpu-c` declined a lane-wise operator (`Add`, `Mul`, ...) over a `BitcastPacked` value, and the oracle's
`Extract` of such an operator panicked `ill-typed Extract: NotPacked`. A `BitcastPacked` under a lane-wise operator now
reads as the `Pack` of its lanes, each sliced from the operand's bits (lane 0 least significant), in the oracle, the
launch interpreter and cpu-c. Lane types are as for a bare `BitcastPacked` (integers, `F32`, `F16`, `Bf16`, `I4`/`U4`).
Verified: the compiled C writes the interpreter's bytes for an `Add` and a `Mul` of two `BitcastPacked` values to `I8`x4,
`U16`x2 and `F32`x2 lanes, bound to a packed local, stored whole, and read one lane at a time.
