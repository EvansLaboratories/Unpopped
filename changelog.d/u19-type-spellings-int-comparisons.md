kind: `std::size_t` and friends lift; comparisons are C `int` in lifted kernels; two oracle gaps
---
The kernel-body walker reads `std::size_t`, `std::int8_t`, `std::int32_t` and the other `std::`/`::` `<cstdint>` names, plus
`unsigned long long int` and `signed long long [int]` (ROADMAP U19, census).

**Wrong values fixed:** a comparison, `&&`, `||` or `!` used as a value was typed as the kernel's compute type, so in a float
kernel `(c > 0) / 2` was 0.5 where C gives 0. It is now a `Cast` of the 0/1 to `I32`; a value that is only tested is unchanged.

Oracle: a comparison of integers stored at a float type no longer panics; a float-to-integer cast inside integer arithmetic is
evaluated (it trapped `Unsupported`), and integer division of such a value is no longer done in floating point.
