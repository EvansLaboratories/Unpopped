kind: a byte reads as `Fp8E4M3FN` (`Bitcast`), and the lifter takes struct values through calls and comparison operators
---
**`Bitcast` between a byte and `Fp8E4M3FN`.** `check_bitcast` accepts `U8` or `I8` to `Fp8E4M3FN` and back as a plain
reinterpretation of the eight bits (no arithmetic, no rounding, no narrowing); every other width pair and `Fp8E5M2` stay
refused. The interpreter reads all 256 patterns through `Cast` to `F32` exactly as an independent OCP E4M3 decode does
(`tests/kernel_bitcast_fp8_e4m3.rs`); `cpu_c` has no 8-bit float, so it declines the kernel by name
(`tests/kernel_bitcast_fp8_declines.rs`).

**Lifter.** `__nv_cvt_fp8_to_halfraw(byte, __NV_E4M3)` lifts as one `Cast` of the byte reinterpreted as `Fp8E4M3FN` to a
half (`__half_raw` reads as a half, `__nv_fp8_storage_t` as a byte); another format, a non-byte argument and the narrowing
conversions decline by name. A function returning a struct by value (its `return`s copy into one result instance),
`auto x = f(s)` of such a call, a call of a sibling method with no object (`as_float()` inside a method), and `<`, `>`,
`==`, `!=` between two instances of a struct that defines the operator (`!=` as `!(a == b)` when it defines none) now lift.
Overload resolution and template deduction read a struct argument by its struct. A float zero in an integer-compute kernel
is the integer zero converted, not a bare float constant. Verified by `tests/kernel_body_fp8_struct_sort.rs`: the decode of
all 256 patterns, and ranks (NaN, signed zeros, subnormals, numeric against bitwise order) against an independent reference.
