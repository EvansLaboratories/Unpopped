kind: refactor
---
Smaller C helper-text functions (U39 slice R): the portable-C source of each half, FP8, sub-byte and complex codec helper is a named constant, so `half_helpers`, `fp8_helpers`, `sub_byte_helpers` and `complex_helpers` are a match over constants. The emitted C is byte-identical.
