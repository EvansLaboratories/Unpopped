kind: test: a struct parameter of 320 fields lowers to serial C and agrees with the interpreter
---
The serial C emitter has no size limit of its own on a struct parameter, so the walker's array bound (320) is not narrowed by it; a test pins that the first, middle and last fields are all spelled, and compares the compiled C with the interpreter where a C compiler is present.
