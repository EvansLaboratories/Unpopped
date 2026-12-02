<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Device-side launch (ROADMAP U49): `Stmt::LaunchGrid`

Built 2026-12-02 on CireSnave's board 539 ruling, verbatim: *"539: CDP2 is a feature built into CUDA by Nvidia.  As such, using that feature with CUDA on Nvidia devices should be considered allowed.  However, you are right to be concerned about lowering it to other targets.  Lets include it but, as we have done with other Nvidia-only features, add a note to other emitter creators that implementing it for non-CUDA targets would likely violate that patent."* The PM ruled it **launch only, no parent wait**. Patent chart and guard: `docs/PATENT-SWEEP.md`, "U49 guard" (findings, not a clearance).

## What the CUDA documentation says

Quoted from the CUDA C++ Programming Guide v13.5 (pages last updated 2026-10-31), read by the unpopped lane 2026-12-02.

- 4.21.4.2.3: "As it is not possible to explicitly synchronize child work from a parent thread, there is no way to guarantee that changes occurring in child grids are visible to threads within the parent grid."
- 4.21.2.1: "the parent grid is not considered complete until all child grids created by its threads have completed".
- 4.21.3.1: "All global memory operations in the parent thread prior to the child grid's invocation are visible to the child grid." The only way to see a child's writes before the parent grid exits "is via a kernel launched into the cudaStreamTailLaunch stream".
- 4.21.3: "Child grids can never access the local or shared memory of parent grids".
- 4.21.4.2.1.1: a child "is not guaranteed to begin execution until the launching thread reaches an implicit launch-synchronization point".
- 5.7.4.8.3: "A parent grid's tail launch does not launch until the parent grid and all work launched by the parent grid to ordinary streams or per-thread or fire-and-forget streams have completed."

### No parent-side wait

CUDA Programming Guide v13.5, section 4.21 "CUDA Dynamic Parallelism" and section 5.7.4 "CUDA Device Runtime" (both pages last updated 2026-10-31), read by the unpopped lane 2026-12-02. Both sections describe CDP2, "the default in CUDA 12.0 and later".

- 4.21.3.1: "With the removal of cudaDeviceSynchronize(), it is no longer possible to access the modifications made by the threads in the child grid from the parent grid."
- 4.21.5.3, CDP2 (the default), at compilation: "Compile error if device code references cudaDeviceSynchronize."
- 4.21.4.2.2: "cudaStreamWaitEvent() is supported, but cudaEventSynchronize(), cudaEventElapsedTime(), and cudaEventQuery() are not."
- 5.7.4.8: "cudaStreamSynchronize() and cudaStreamQuery() are unsupported by the device runtime. A kernel launched into the cudaStreamTailLaunch stream should be used instead when the application needs to know that stream-launched child kernels have completed."
- 5.7.4.8.2, fire-and-forget: "No other grid launches can depend on the completion of a fire-and-forget launch, except through the implicit synchronization at the end of the parent grid."
- 5.7.4.8.3, tail: "Grids launched into the tail launch stream will not launch until the completion of all work by the parent grid, including all other grids (and their descendants) launched by the parent in all non-tail launched streams, including work executed or launched after the tail launch."

Two sentences can be read as a wait at a tail launch, so they are quoted too. 4.21.4.2.1.1: the launching thread "will continue to execute until it hits an implicit launch-synchronization point, such as at a kernel launched into the cudaStreamTailLaunch stream". A comment in the 4.21.4.1 example, above a tail launch: "implicitly synchronizes: waits for child to complete". Our reading: what waits is the tail grid's launch, since by 5.7.4.8.3 the parent goes on executing and launching after the tail launch statement.

Legacy CDP1 (opt-in with `-DCUDA_FORCE_CDP1_IF_SUPPORTED`, compute capability below 9.0) does keep `cudaDeviceSynchronize` in device code. `LaunchGrid` models CDP2 only.

## The statement

`LaunchGrid { callee, grid, block, stream, args }`, `stream` one of `Null`, `FireAndForget`, `Tail`. `callee` is a module function with no launch or result of its own, not also called; `grid` is three `U32` values; `args` are scalars and the parent's buffers, each buffer once (a child reaches no `Shared` or `Private` storage). A `LaunchGrid` appears in a launched kernel, never in a called function, and not in a launch of several devices.

## The oracle

Launched grids run after the parent grid: `Null` and fire-and-forget in launch order, then tail grids in order, each with everything it launched. This is one legal schedule. It does **not** report the race of a parent touching, after the launch, memory the child writes. At most 2048 launches per grid (the device runtime's default pending-launch count). A grid extent of zero traps.

## Not built

Named streams and events, dynamic shared memory per launch, recursion through a launch (a cycle through a `LaunchGrid` is `CallCycle`), launch error codes. Bounded recursion of calls is `docs/design-bounded-recursion.md`.

— lane: unpopped
