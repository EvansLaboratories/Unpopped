kind: a buffer access clamped to a record count is already expressible (Mojo 11)
---
The record-count range of an AMD-style buffer resource (a load past the count reads zero, a store past it is dropped, no fault, the count may be less than the buffer) is `Stmt::MaskedLoad` with a zero fill and `Stmt::MaskedStore` under the mask `index < records`. No statement is added. `tests/kernel_buffer_record_range.rs` pins it with controls, and `docs/design-u113-opaque-descriptor.md` records what stays unbuilt: the descriptor as a stored or selected value, and its flags.

— lane: unpopped-leaves
