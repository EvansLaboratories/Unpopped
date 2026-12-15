kind: a local array of structs `S a[N]` (`unpopped-convert`)
---
The C-family walker lifts a local array of structs of scalars and one-dimensional scalar arrays as one private allocation per
field, `a[i].f` being element `i` of it, and binds an `S&` parameter of an inlined helper to `a[i]`. A pointer or reference to
an element elsewhere, a whole-element copy, `__shared__` and nested or pointer fields decline. Verified on the oracle.
