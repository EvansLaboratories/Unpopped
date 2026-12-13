kind: `++`/`--` on elements, members, lanes and memory scalars lift
---
`unpopped-convert`: the C-family walker lifts `++` and `--` on a buffer or array element, `*p`, a struct member, a vector lane and a scalar whose address is taken, as a statement and as a value. Verified on the launch oracle (`tests/kernel_body_element_increment.rs`).
