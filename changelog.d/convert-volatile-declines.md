kind: **BREAKING**: `unpopped-convert` declines a `volatile` qualifier instead of dropping it
---
The kernel-body walker ignored `volatile`, so `volatile float* p` (and the cast, local, helper-parameter and `typedef`
forms) lifted as a plain access that a backend may remove or merge. It now declines by name. `asm volatile` is
unchanged. Lifting to `Stmt::MarkedLoad` and `Stmt::MarkedStore` is not done here.
