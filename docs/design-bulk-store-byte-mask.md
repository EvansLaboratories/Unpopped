# Byte mask on the shared-to-global bulk copy

Status: built (local). ROADMAP: union row CuTe 45.

`Stmt::CopyBulkStore` gains `byte_mask: Option<u16>` (PTX `cp.async.bulk` shared-to-global with `.cp_mask`).

**As read from the PTX ISA page** (docs.nvidia.com, PTX ISA 9.4, section 9.7.10.28.4.1 `cp.async.bulk`): the operand `byteMask` is 16 bits, one per byte of a 16-byte chunk; bit `i` controls byte `i` of each 16-byte chunk of the source; "If the bit is set, the byte is copied." The pattern repeats for every 16-byte chunk of `size`. The qualifier was introduced in PTX ISA 8.6 and needs `sm_100` or higher. It appears on the shared-to-global forms only.

**Not stated by the page: what a clear bit leaves in the destination byte.** The IR does not fill this in. A kernel must not read a destination byte whose bit is clear. The interpreter leaves such a byte as it was, which is the interpreter's choice and not a claim about hardware.

- `None` copies every byte, as before; a `Some(0xFFFF)` mask is the same copy.
- The size rule is unchanged: a multiple of 16 bytes, so the mask always covers whole chunks.
- Only an NVIDIA emitter lowers a masked copy. `unpopped-cpu-c` refuses the statement as before; a peer destination stays refused by the interpreter.
- The mask is a constant here. A register-held mask is a later widening.
- Narrow elements: the interpreter refuses a masked copy of an element narrower than a byte.

Breaking: `Stmt::CopyBulkStore` has a new field, so every construction and every exhaustive pattern changes.
