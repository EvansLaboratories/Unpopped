kind: `memcpy` writes a scalar local whose address is taken, and reads `sizeof x`
---
A scalar local whose address is taken anywhere in the source is held in memory, and `memcpy(&h, &b, sizeof h)` into one declined
with `not a scalar local`; it now writes it. The size written `sizeof h`, without parentheses, is read (ROADMAP U19;
`tests/kernel_body_memcpy_locals.rs`).
