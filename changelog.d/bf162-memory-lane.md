kind: `__low2float` and `__high2float` of a `__nv_bfloat162` memory element read it as bfloat16
---
`__low2float(x[i])`, `__high2float(x[i])`, and the `half`/`bfloat16` lane extractions, taken straight from an element of a `__nv_bfloat162*` buffer now read that element as two bfloat16 lanes instead of declining with "a read of a 2-lane Bf16 vector as a 2-lane F16 vector" (an element bound to a local first already lifted). A `__half2*` element still reads as half. `tests/kernel_body_half2_vectors.rs` pins both; one seeded mutation (the buffer type test) turns it red.
