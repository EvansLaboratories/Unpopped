<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Design (HELD, no code): device-side launch and bounded recursion (ROADMAP U49, PM Q9 ruled A for both)

Written 2026-11-28 by `unpopped-leaves`. **Design note only: U49 stays HELD, no code, until the patent read below is done** (pm-kernels, from unpopped-patents-2's read of 2026-11-28; findings not advice, not a clearance): `US10915364B2`, `US9436504B2`/`US20130305250A1`, `US9891949B2` and `US9928109B2` are **outside as read**; **`US12650881B2` is NEEDS MORE**: claims 1 and 11 recite a thread synchronization barrier holding the parent thread arrays until the child grids complete, plus a cache-store step to GPU memory visible to the child grids, and the first half tracks launch plus wait. Its specification, prosecution history and family are the **open read**. No claim read recites the recursion depth bound.

## What is proposed (so a reader can judge it, not to be built yet)

- **Recursion with a stated depth bound** (the part no claim read recites): lift the `KernelError::CallCycle` refusal (`kernel_module.rs`, a back edge in the call graph) for a function that **declares** `max_depth` (a new `KernelFn` field, `serde(default)`, additive); the oracle keeps a call-depth counter and traps `KernelTrap::DepthExceeded { limit }` past it; `check_module` refuses a cycle through a function with no declared bound (the current error, unchanged). Emitters: C recursion with a depth guard argument; an emitter that cannot recurse declines by name. This is separable from the launch and could be built alone if the patent record allows it (a question for pm-kernels, not decided here).
- **Device-side launch**: a statement `Stmt::LaunchGrid { callee, grid, block, args }` that starts a child grid of a named function of the module, run by the oracle as a nested launch whose memory view includes the parent's earlier writes, with an **explicit** wait statement before the parent reads the child's results. **This is the part the open read touches** (a barrier that holds the parent until the child grids complete, with the child's stores visible to it is exactly "launch, then wait, then see"); any design here must be re-read against `US12650881B2` before a line is written, and the wording of the wait (a statement, a scope) may need to change.

## What is not claimed

No semantics for relaxed visibility between parent and child, no streams or graphs inside a launch, no dynamic parallelism limits (pending launch count, nesting depth of the hardware): all deferred until the read and a consumer's measured need.

## Patent

As above: four outside as read, one open. The word for any doc is "outside as read", never "clear".

— lane: unpopped-leaves
