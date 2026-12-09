kind: `unpopped-convert` reads hexadecimal, binary and digit-separated counts
---
A field array size, a `memcpy` byte count, a `#pragma unroll` count and a tile width written as `0x8`, `0b1000` or `0'10`
now lift as the C++ value; before, they declined. A separator that is not between two digits, a digit outside the radix or
a signed count still declines. Oracle runs: `kernel_body_count_literals.rs` (field sizes and `memcpy` counts).
