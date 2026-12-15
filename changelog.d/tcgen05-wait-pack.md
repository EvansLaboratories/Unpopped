kind: **BREAKING**: `Stmt::Tcgen05WaitLd` / `Tcgen05WaitSt` and `.pack::16b` / `.unpack::16b` on `tcgen05.ld` / `.st` (U7)
---
Union rows of `tcgen05.wait` and pack/unpack, oracle and checker only (serial C refuses; NVIDIA only). Source: PTX ISA 9.5
9.7.18.6.2, 9.7.18.8 and 9.7.18.10.4.1.

- `Stmt::Tcgen05Ld` and `Stmt::Tcgen05St` gain `pack: bool` (left out of stored kernels when false). The register side is then a
  16-bit `Private` allocation of twice the length, one element per column, so no register half is chosen.
- `Stmt::Tcgen05WaitLd` and `Stmt::Tcgen05WaitSt` are this thread's completion of its earlier loads and stores.
- **The oracle now refuses kernels it used to run:** an access of a stored cell before the storing thread's `wait::st`
  (`KernelTrap::TensorStoreUnwaited`), and a write of a loaded cell before the loading thread's `wait::ld`
  (`KernelTrap::WriteToInFlightAsyncRead`). Reading loaded registers needs no wait (a true register dependency).
- Not modelled: the warp rendezvous of `tcgen05.wait`; the upper half of a cell after `.unpack::16b` (PTX does not state it;
  the oracle writes zero).
