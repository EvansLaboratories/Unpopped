kind: **BREAKING**: wgmma int8 inputs and an f16 accumulator; `AccumSpec::Bf16x6`
---
`Stmt::Wgmma` accepts `I8`/`U8` inputs (one type for both) with a wrapping `I32` accumulator, and an `F16` accumulator for `F16` and 8-bit float inputs (K-major operands); the oracle runs both against references written in the tests. `AccumSpec::Bf16x6 { k_step }` splits each `F32` input into three bf16 parts and sums the six leading products. Breaking: kernels the checker refused before are now accepted, and `AccumSpec` has a new variant.
`TileMma` also takes 8-bit float (`E4M3`, `E5M2`) operand tiles into an `F32` accumulator.
`Stmt::Tcgen05Mma` takes `I8`/`U8` operands in any signedness pair (`.kind::i8`) into `I32` tensor memory, wrapping.
