kind: **BREAKING**: `Stmt::CopyBulkStore` gains `byte_mask: Option<u16>`, a byte mask on the shared-to-global bulk copy
---
The byte mask of the shared-to-global bulk copy: bit `i` says whether byte `i` of every 16-byte chunk of the source is copied. `None` is the previous behaviour. The interpreter runs a masked copy, leaving a clear byte as it was (the ISA text does not state it); only an NVIDIA emitter lowers it. Add `byte_mask: None` to existing constructions. See `docs/design-bulk-store-byte-mask.md` and `tests/kernel_bulk_store_mask.rs`.
