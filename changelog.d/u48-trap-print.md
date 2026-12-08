kind: **BREAKING**: `Stmt::Trap` and `Stmt::Print` (ROADMAP U48 c, d)
---
`Stmt::Trap` ends the launch in failure; the oracle returns `KernelTrap::DeviceTrap` and `unpopped-cpu-c` returns status `3`.
`Stmt::Print { parts }` takes literal text and scalar values; `oracle::capture_prints` collects the values (not formatted
text) for any `run_*` call. `unpopped-cpu-c` refuses `Print`. `KernelEffects` gains `traps` and `prints`. Covers Slang
union rows 45 (the `printf` and abort parts) and 61, and Triton row 67. Breaking: `Stmt` is exhaustive.
