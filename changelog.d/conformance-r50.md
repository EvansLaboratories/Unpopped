kind: test
---
Conformance round 50: a mutation pass over the buffer-role scan in `roles.rs` (U19). New `kernel_body_roles_edges.rs` pins that a write inside an if arm, an else arm, a counted loop or a while loop keeps a buffer ReadWrite, and that a layout-read buffer written by another route inside a while loop is refused.
