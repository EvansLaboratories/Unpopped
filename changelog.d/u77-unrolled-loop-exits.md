kind: a constant loop with `break` or `continue` no longer unrolls
---
`unpopped-convert` fix: a constant `for` whose body held a `break` or `continue` was unrolled into the loop around it, so those statements left or restarted the outer loop (wrong results, no error), and with no outer loop the kernel failed `check_kernel`. Such a loop now lifts as a loop (`tests/kernel_body_constant_loop_exits.rs`).
