kind: `F8UE4M3` is admitted as a stored kernel element (U47)
---
`check_kernel` accepts `F8UE4M3` (the NVFP4 scale) as a buffer, scalar parameter, local or allocation element; a value of
it is read and written through a `Cast`. It is still declined as the compute type (`DtypeNotComputed`), and `F8E3M4` is
still declined everywhere.
