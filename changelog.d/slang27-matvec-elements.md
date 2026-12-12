kind: **BREAKING**: `Stmt::MatVec` and `Stmt::OuterAccumulate` take half, FP8 and 8-bit integer factors
---
`matrix` and `input` (`row` and `col` for `OuterAccumulate`) may each be `F32`, `F16`, `Bf16`, `Fp8E4M3FN` or `Fp8E5M2`,
with the sums in `F32`, or each `I8` or `U8`, with the sums in `I32` (exact, then wrapped). Before, all operands were
`F32`. The statements and their fields are unchanged, so nothing stops compiling, but **an emitter that lowers either
statement must now read the element of each place and decline a combination it cannot spell**; one that assumes `F32`
would emit a wrong program. `unpopped-cpu-c` still refuses both statements by name. No emitter lowering is added.
Checker and oracle tests in `crates/unpopped/tests/kernel_matvec.rs`. Union row Slang 27.
