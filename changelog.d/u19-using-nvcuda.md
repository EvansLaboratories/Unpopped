kind: fix: lift `using namespace nvcuda;` in a kernel body (U19)
---
The C-family kernel-body walker reads `using namespace nvcuda;` inside a function as no statement (it declined `flash_decoding_split_kernel_tc`). Every other `using` directive or declaration still declines by name, since it can change name lookup. Tests: `tests/kernel_body_using_nvcuda.rs`.
