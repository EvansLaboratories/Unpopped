kind: **BREAKING**: `F8E3M4` is a stored kernel element; arithmetic on `F8E3M4` or `F8UE4M3` without a `Cast` is refused
---
`check_kernel` now admits `F8E3M4` as a buffer element, scalar parameter, local and allocation, as it already did `F8UE4M3`:
the byte is held and copied, and the value is read and written through a `Cast`. Both are still refused as the compute type.
An emitter that relied on `check_kernel` to stop `F8E3M4` must decline it itself (`unpopped-cpu-c` does).

**Fix, breaking:** `check_kernel` admitted arithmetic directly on a stored `F8UE4M3` value. It is now
`TypeError::OpNotComputed`, for `F8E3M4` too; `Cast` the value to a compute float first. `Cast`, `Select` and `Bitcast` are
unchanged.

Verified on all 256 `F8E3M4` codes against a decode written from the format statement
(`crates/unpopped/tests/kernel_e3m4_storage.rs`).
