kind: struct brace lists take array fields and leave fields out; `p++` moves a pointer
---
`unpopped-convert`: a struct brace list may give an array field its own list and may leave trailing fields out (zero, as in C), and `++`/`--` moves a pointer local as a statement. Passing a struct field to a reference parameter still declines. Expected values are MSVC's (`tests/kernel_body_struct_values.rs`).
