kind: `GroupKind::Nested`, a struct local group with aggregate fields
---
`GroupKind::Nested { fields }` lets a local group's field be a struct, an optional, an enum or another nested struct
(`GroupField`, `InnerGroup`). The group's locals stay the flat leaf locals, so `CallArg::Group` is unchanged.
`check_kernel` checks each inner shape on its own locals, requires the fields to cover the locals exactly and bounds the
depth at 16. Covers part of Slang union row 36; an aggregate chosen by a condition and aggregates in memory are not
covered. Additive: `GroupKind` is `non_exhaustive`.
