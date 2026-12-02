kind: **BREAKING**: `Stmt::LaunchGrid`, a device-side grid launch with no parent wait (U49)
---
`Stmt` gains `LaunchGrid { callee, grid, block, stream, args }` and there is a new `LaunchStream` (`Null`, `FireAndForget`, `Tail`): CUDA dynamic parallelism (CDP2). There is no wait statement, as CDP2 has none. `check_module` checks it, `run_launch_module` runs the launched grids after the parent grid (tail grids last), and `unpopped-cpu-c` declines it by name. Emitters for non-CUDA targets must decline it: see the patent note on the statement.
