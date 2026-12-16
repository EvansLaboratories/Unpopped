kind: test: the Baracuda write-slice and FFT scale kernels, instantiated over byte-width and complex structs, run through the pointer-to-struct path
---
`write_slice_byte_kernel` over a 1, 2, 4 and 16-byte blob and `scale_inplace_c32` / `scale_inplace_c64` (single and double precision) lift with the caller's own struct layout and run in the oracle against hand-worked bytes. No lifter change.
