kind: feat: MemorySpace::Generic, a pointer whose memory kind is decided at run time (U87)
---
A pointer local declared `LocalDecl::pointer(elem, MemorySpace::Generic)` may be set to point into global, shared,
private or constant memory, and which one it holds can differ between threads and change while the kernel runs. The
checker, the interpreter and `unpopped-cpu-c` take it. A pointer of one space still cannot be set from a `Generic` one,
and no allocation can be declared `Generic`. A store through such a pointer is refused if any memory it may name is
read-only. Arrays of pointers and pointer/integer conversion are not part of this.
