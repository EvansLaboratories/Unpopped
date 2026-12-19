kind: a pointer stored in an array whose base has another element type (a byte buffer viewed as `T`) declines by name instead of lifting an invalid pointer (U19)
---
A pointer into a byte buffer or allocation, viewed as `float*` at a known whole-element offset and stored in an array of pointers, lifted to a pointer the checker rejected as `Invalid`. It now declines by name: an IR pointer is typed by its base. A wrapping integer conversion of an offset also keeps its alignment divisor.
