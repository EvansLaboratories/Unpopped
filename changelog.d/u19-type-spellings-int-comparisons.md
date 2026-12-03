kind: `std::size_t` and friends lift; comparisons are C `int` in lifted kernels
---
The kernel-body walker reads `std::size_t`, `std::int8_t`, `std::int32_t` and the other `std::`/`::` `<cstdint>` names, plus
`unsigned long long int` and `signed long long [int]` (ROADMAP U19, census).

A comparison, `&&`, `||` or `!` used as a value is typed as C `int`: it is a `Cast` of the 0/1 to `I32`. A value that is only
tested is unchanged.

Oracle: integer comparisons stored at a float type, and float-to-integer casts inside integer arithmetic, evaluate with integer
semantics.
