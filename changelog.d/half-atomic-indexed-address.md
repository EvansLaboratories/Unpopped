kind: the half-precision atomic max, min and multiply helpers take `&p[i]`
---
A call such as `atomic::max<__half>(&out[1], v)` declined with `an element that is not a buffer's`, because `&out[1]` on a
buffer lifted as an indexed element and the loop needs a byte address. It now asks for the address as a pointer, as `out + 1`
already did (ROADMAP U19; `tests/kernel_body_half_atomic_cas.rs`).
