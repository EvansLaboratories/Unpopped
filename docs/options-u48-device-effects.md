<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: device-side effects (ROADMAP U48, PM Q8 ruled A)

Written 2026-11-28 by `unpopped-leaves` (pm-kernels: "U48 note first"). **Options only: no code.** Patent status (unpopped-patents-2, 2026-11-28, `lane/patents-2-b3`; **findings not advice, not a clearance**, outside as read where stated): **(b) `nanosleep` US10817295B2, (c) `trap` US8522000B2, (d) `printf` US8752018B2 are outside as read; (a) the hardware-register reads (`%smid`, `clock64`, `%globaltimer`, cluster registers) are NOT CLEARED (search null, unread): (a) is HELD and not designed beyond what is below.**

## What exists

`ExecId` (exec.rs) has thread, block, grid and lane ids, **no** `smid`, clock, `globaltimer` or cluster register; `Stmt` has **no** sleep, trap or print (0 hits for `Nanosleep`, `Trap`, `Printf` at origin/main; control: `ProxyFence` and `Assume` are found). The oracle's traps are `KernelTrap` variants. `KernelTrap` is `non_exhaustive`; **`Stmt` is exhaustive**, so each new statement below is a breaking release like `Stmt::ScheduleHint` (29 files name `Stmt::Assume`).

## (b) timing statements (`__nanosleep`, `clock()` read as a statement)

`Stmt::Sleep { nanos: ScalarExpr }`: the oracle does nothing (time has no meaning in a deterministic interpreter); `check_kernel` types `nanos` as an unsigned integer. Emitters: CUDA `__nanosleep(n)`; cpu-c ignores it (always correct). One statement; **breaking**. (The clock **read** is (a) and is held.)

## (c) `trap`

`Stmt::Trap`: terminates the whole launch with a **typed** oracle trap `KernelTrap::Trapped` (new variant, `non_exhaustive`), which the conformance tests assert like any trap; `check_kernel` accepts it anywhere (a trap is control flow that never returns, like `Return` it ends the block statement list: the checker's unreachable-code rule applies). Emitters: CUDA `__trap()`; cpu-c returns a nonzero status (a new documented status, e.g. 5, next to 1 to 4). One statement; **breaking**.

## (d) `printf` into a captured channel

`Stmt::Print { format: String, args: Vec<ScalarExpr> }` and a launch output `Vec<PrintedLine>` returned beside the buffers (`run_launch_captured`, additive), formatted by the oracle from the format string with a **closed set of conversions** (`%d %u %x %f %g %s`-free: integers and floats only, widths and precisions refused by name until a row needs them), one line per executing thread in the oracle's deterministic order. `check_kernel` checks the conversions against the argument types. Emitters: CUDA `printf(fmt, args...)`; cpu-c appends to a buffer the harness reads (a new entry-point argument: an additive ABI change for kernels that use it, declined by name for the rest). One statement; **breaking**; the format string is data in the kernel (`serde`), so a kernel with a print has a different revision hash from one without.

## Recommendation

Build **(b), (c), (d)** as three statements in **one breaking release** (they share the same take chain), after the `ScheduleHint` and libm releases (0.66.0, 0.67.0): the 29-file chain is paid once more, not three times, if the three land together. **(a) waits on the patent read** and is not part of that release. Order of work inside the release: (c) `trap` first (smallest, a typed trap), then (b), then (d) (the only one with an ABI).

## Tests (red first, one family per statement)

`Sleep`: a kernel with sleeps computes the bytes it computes without them (the `ScheduleHint` pattern); `Trap`: the oracle returns `KernelTrap::Trapped`, the C returns the status, a trap in a branch not taken does not trap; `Print`: the captured lines equal a Rust-formatted reference for each conversion, an unsupported conversion is refused by name at check time, and a kernel without a print is unchanged. Mutants: the trap dropped, the print ignored, the format arguments swapped.

— lane: unpopped-leaves
