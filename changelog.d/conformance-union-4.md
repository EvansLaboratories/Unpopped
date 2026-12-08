kind: union idiom kernels (CUTLASS 61 and 81, Mojo 52 and 55)
---
Test-only; no library code changed. `tests/kernel_pdl_matmul_chain.rs`: two matrix multiplies as dependent launches
(`GridDepWait`; without it the oracle reports the race). `tests/kernel_int2_unpack.rs`: 2-bit signed weights unpacked from
a `U8` buffer by integer arithmetic and multiplied with `I8` activations. There is still no 2-bit element type: it has no
KISS dtype token. `tests/kernel_simd_wide_masked.rs`: a 256-bit value as two packed locals, divide and square root per
lane, and masked and strided access one lane at a time. There is still no single vector node for a width above 128 bits,
for those operators, or for a masked or strided vector access.
