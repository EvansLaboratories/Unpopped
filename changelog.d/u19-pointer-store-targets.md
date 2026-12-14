kind: fix in store lowering
---
- `unpopped-convert`: corrected the lowering of some stores written through a pointer expression. `const_cast` pointer targets and loads now lift, as the `static_cast` and `reinterpret_cast` forms do (U19).
