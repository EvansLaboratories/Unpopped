kind: `unpopped-cpu-c`: `CopyAsync` copies packed 4-bit elements one per destination element
---
`CopyAsync` from a packed 4-bit buffer: the emitted C copied one packed byte per element, giving wrong values (measured at 0.45.12, 0.60.20 and 0.69.3); by
reading the code it also read past the end of the source buffer (not run). Fixed.

`CopyAsync` from an `I4` or `U4` buffer now unpacks one element for each destination element, as `Load` does, so the
emitted C writes what the launch interpreter writes. Odd first elements and a `valid` count are covered. Verified by
`tests/kernel_async_copy_emit_agrees.rs` (compiled C against `run_launch`).
