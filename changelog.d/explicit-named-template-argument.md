kind: a template argument written as a file-scope constant or arithmetic over one binds in a call whose other parameters are deduced (U19)
---
`put<SCALE * 2>(y, x)` and `tile_load_row_major<THREADS>(tile, src, stride)` (a named `constexpr` as the written argument) now bind the argument as a constant of the body; before, only a literal integer was read. A name that is no integer constant declines by name. Checked on the oracle (`tests/kernel_body_explicit_named_arg.rs`).
