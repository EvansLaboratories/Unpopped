kind: a `Private` array passed to a callee is spelled in C
---
`unpopped_cpu_c::lower_module` declined a `CallArg::Alloc` naming a `Private` allocation, which `check_module` admits and the oracle
runs. It now passes the calling thread's slice of the array, with the same one-dimensional shape and stride a `Shared` array gets.
Compiled and run against `run_launch_module`, with two seeded mutants of the slice offset caught
(`kernel_module_emit_agrees.rs`).
