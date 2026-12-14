kind: feat: a 16-bit element's address rounded down to its word, in C source (U115)
---
`uintptr_t a = reinterpret_cast<uintptr_t>(p);` followed by `(unsigned int*)(a & ~uintptr_t(3))` and `a & 2` now lifts to
byte offsets of `p`'s buffer, so a 32-bit compare-and-swap over 16-bit elements becomes a `Place::Raw` atomic that the
emitters already lower. It needs the new `LiftContext::with_buffer_alignment`: the caller states that the buffer is passed
at a multiple of 4 bytes, and the launcher must keep it. Without that claim the source is read as before. The integer
may be masked in those two ways only; any other use declines. The helper's first plain read is kept, so the interpreter
reports a race when two threads hit the same word. Verified by running the lifted kernels in the interpreter
(`tests/kernel_body_word_address.rs`).
