kind: test
---
Conformance round 56: a mutation pass over struct values through calls and operators in `struct_ops.rs` (U19). New `kernel_body_struct_ops_edges.rs` pins `auto` and `const auto` taking a struct from a call (through an alias or a template), an operator with a comment before its parameter, and an operator whose parameter is a pointer being refused by name.
