kind: 128-bit atomic `Exchange` and compare-and-swap (U64)
---
`check_kernel` and the launch interpreter take a `Stmt::AtomicRmw` `Exchange` and a `Stmt::AtomicCas` on an `I128` or
`U128` buffer or `Shared` element (CUDA 128-bit `atomicExch`/`atomicCAS`): all 128 bits are compared and moved. The
arithmetic and bitwise ops, `I256`/`U256` and the multicast place are refused. No patent search or read was done.
