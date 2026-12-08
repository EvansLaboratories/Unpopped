kind: `block_layout`, std140 / std430 / scalar member offsets
---
`block_layout::{BlockType, member_offsets, derive_params}` derives block offsets under a `LayoutRule` for scalar,
vector, array and struct members (union row Slang 12). Additive. `tests/block_layout.rs` checks hand-worked offsets for
all three rules and the refusals.
