kind: `__shared__` scalars lift; `__shared__` declarations lift as shared or decline
---
- **Changed (convert):** `__shared__` arrays and scalars lift as block-shared storage wherever `__shared__` stands among the
  specifiers; `__shared__` vectors, structs and `auto` decline by name.
- **Added (convert, U19):** `__shared__ T x;` scalars lift as one-element `Shared` allocations (load, store, compound
  assignment, integer `++`/`--` statements, atomics through `&x`).
