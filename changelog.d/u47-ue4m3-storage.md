kind: `F8UE4M3` is admitted as a stored kernel element (U47)
---
`check_kernel` accepts `F8UE4M3` (the NVFP4 scale) as a buffer, scalar parameter, local or allocation element; a value of
it is read and written through a `Cast`. It is still declined as the compute type (`DtypeNotComputed`), and `F8E3M4` is
still declined everywhere.

Of the block-scaled `mma.sync` atoms this makes one runnable, `mxf4nvf4` with `ue4m3` scales per 16; the `ue8m0`-scaled `mxf4nvf4` and `mxf8f6f4` atoms already ran (`tests/mma_atoms_blockscaled_run.rs` runs all of them).
