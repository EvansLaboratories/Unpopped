kind: fix
---
The enumerators of an unnamed `enum { A, B };` at file scope are now read; they were declined as unknown names. An unnamed enum inside a struct is still not read.
