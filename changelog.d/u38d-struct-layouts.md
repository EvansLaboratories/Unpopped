kind: caller-stated struct layouts in the CUDA kernel-body lifter (U38d, additive)
---
`LiftContext::with_struct_layout(name, StructLayout)` states a C struct's `sizeof` and field offsets, as the caller's compiler
reports them; the lifter derives no layout and checks the one given is self-consistent. With it, a `const void*` cast to a pointer
to that struct reads scalar, array and vector-typed fields as byte-offset loads. A write to a buffer read this way, a layout over a
local or shared array, and a struct read whole decline by name.
