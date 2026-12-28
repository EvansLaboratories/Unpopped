kind: **BREAKING**: `Stmt::Tcgen05MmaPair` takes `a_tmem` and `block_scale`
---
The two-block `tcgen05.mma` gains the two operands `Stmt::Tcgen05Mma` already has: `a_tmem` (each block's rows of `A`
from its tensor memory, at `m = 256` only) and `block_scale` (`.kind::mxf8f6f4` at `K = 32`, the FP4 kinds at `K = 64`,
and 96 or 128 at `m = 256`; PTX ISA 9.5 Table 50). Both default to `None`; a consumer that builds or destructures the
statement needs them. An emitter that matches with `..` must refuse what it does not print.

NVIDIA only, refused by name by the interpreter and `unpopped-cpu-c` as the statement already is. Verified by
`tests/kernel_tcgen05_pair.rs`; there is no result to compare.
