kind: test
---
Kernels the converter lifts from C (a vector local from `auto`, a helper returning a vector, a braced scalar, a vector kernel parameter, a local array of structs) now also run through the serial C emitter and must leave the interpreter's bytes. A vector element of a pointer parameter lifts to a byte-offset access, which that emitter declines by name; that decline is pinned.

The three host-compiler helpers the lifted-kernel differential uses are copies in `unpopped-convert/tests/support/`, so no test reads a file outside its crate.
