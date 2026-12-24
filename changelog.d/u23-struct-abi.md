kind: `CpuC::lower_kernel_with` and `StructAbi`: a struct parameter as a C struct, by value or by address
---
`unpopped-cpu-c` can now pass a struct-typed parameter (ROADMAP U23) as one C `struct` argument instead of one argument per field:
`CpuC::lower_kernel_with(kernel, StructAbi::ByValue)`, or `ByAddress` for a `const` pointer to it (a `__grid_constant__` parameter).
`StructAbi::Flattened`, and `lower_kernel`, keep the old signature. The kernel body is the same function, now `static`, which an exported
entry point forwards to field by field; the interface carries the `ParamsBlock` of the struct parameter when there is exactly one, with
`by_address` set for `ByAddress`. A launch of several devices with a struct parameter declines by name. Compiled with gcc and run for
both forms against `6.25`, with a seeded mutant of the field forwarding showing the check can fail.
