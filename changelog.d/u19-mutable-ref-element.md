kind: **feat**: a `T&` parameter binds to a memory element
---
- **Added (convert, U19):** a mutable reference parameter of an inlined function binds to a memory element: reads and writes are
  loads and stores at the index the call saw. Oracle runs in `kernel_body_mutable_ref_element`.
