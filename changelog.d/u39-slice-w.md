kind: refactor
---
Smaller kernel oracle (U39 slice W): `raw_span` hands its buffer-argument checks to `raw_root`; `tcgen05_ld` takes the statement (it had 9 parameters) and hands the compressed store to `store_compressed`. No behaviour change.
