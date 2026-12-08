kind: `run_dependent_launch`, a two-launch oracle for `GridDepWait` (additive)
---
`oracle::kernel_pdl::run_dependent_launch` runs a prerequisite grid and then a dependent grid that shares some of its
buffers. A dependent thread's access that conflicts with one of the prerequisite grid is a `DataRace` unless the thread
executed `GridDepWait` first, or passed a barrier or acquired a release from a thread that had. Atomics of the two grids
at a scope that covers both need no wait. `run_launch` is unchanged. Tests: `tests/kernel_dependent_launch.rs`.
