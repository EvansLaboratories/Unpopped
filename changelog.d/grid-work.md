kind: **BREAKING**: `Stmt::StreamKShare`, `Stmt::WorkRequest` and `Stmt::GridRegisters`, sharing work and registers between the blocks of a grid
---
Three statements that only an NVIDIA emitter lowers; the reference interpreter and `unpopped-cpu-c` refuse each by name.

- `Stmt::StreamKShare` gives a block its contiguous run of the contracted-axis steps of all the output tiles. `WorkDivision::StreamK` stays a hint on the schedule.
- `Stmt::WorkRequest` asks to take over a block of the launch that has not started (cluster launch control).
- `Stmt::GridRegisters` takes registers from, or gives them to, a pool shared by the blocks of a grid, with the new `GridRegisterOp`. A role is a branch on the block index.

New `KernelError::GridWorkUnsupported`. Verified by the checker's type, count and divergence rules and by the refusals (`tests/kernel_grid_work.rs` in `unpopped` and `unpopped-cpu-c`).
