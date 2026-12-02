kind: bounded recursion: `KernelFn::max_depth` lets a function lie on a cycle of calls (U49)
---
A function that declares `max_depth` may be on a cycle of calls; every function on the cycle must declare one, the bounds on cycles sum to at most 64, and a call past a bound traps `KernelTrap::DepthExceeded`. A cycle without the bound, or through a `LaunchGrid`, stays `KernelError::CallCycle`. `unpopped-cpu-c` declines a function with a `max_depth` by name.
