kind: a pointer cast to a vector-type alias lifts
---
- `unpopped-convert`: `reinterpret_cast<cuFloatComplex*>(p)` and `(cuDoubleComplex*)p`, and casts to any other alias of a vector type, lift like the cast to the vector type itself (U19).
