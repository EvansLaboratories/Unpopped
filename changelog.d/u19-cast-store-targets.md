kind: stores through a named cast
---
`unpopped-convert`: `static_cast`, `reinterpret_cast` and `const_cast` in a store target are not taken for calls with side effects, so `*reinterpret_cast<float4*>(p) = v` lifts (`tests/kernel_body_cast_store_targets.rs`).
