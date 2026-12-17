kind: cpu-c spells a NaN constant by its bit pattern
---
An `f64` NaN and an `f32` quiet NaN constant now keep their sign and payload in the generated C: they are spelled as a C99 union compound literal over the integer bits instead of the `NAN` macro, whose sign and payload the C implementation chooses. Finite values, infinities and signed zero are unchanged. An `f32` NaN whose payload does not fit the `float` declines by name. `tests/nan_constant_bits.rs` covers each form; a seeded mutation of the payload shift and of the sign bit turns it red.
