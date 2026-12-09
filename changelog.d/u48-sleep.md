kind: **BREAKING**: `Stmt::Sleep`, a timed pause
---
`Stmt` is exhaustive and gains `Sleep { nanos }` (`__nanosleep`; ROADMAP U48(b)). `check_kernel` takes an unsigned integer
duration. The oracle evaluates it and does not wait; `unpopped-cpu-c` emits nothing.
