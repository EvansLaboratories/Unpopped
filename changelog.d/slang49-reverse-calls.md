kind: `unpopped-autodiff` reverse mode covers calls (Slang union row 49)
---
`reverse_module(&module, entry, &wrt)` differentiates a kernel that calls other functions of its module. Each call is replaced by the body of its callee over new locals, so the result is one function and the reverse sweep needs no rule of its own for a call. Recursive functions, callees with allocations or early returns, and more than 1024 calls after inlining are refused (`tests/reverse_through_calls.rs`, checked as the transpose of `forward_module`).
