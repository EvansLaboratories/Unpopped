<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Design (BUILT 2026-12-02, board 539): bounded recursion, the separable half of ROADMAP U49 (option C of CireSnave board 530)

**Built:** `KernelFn::max_depth`, `KernelTrap::DepthExceeded`, `tests/kernel_bounded_recursion.rs`. Differences from the note below: the bounds of the functions on cycles sum to at most 64; a cycle through a `LaunchGrid` stays refused; `unpopped-cpu-c` declines a `max_depth` by name instead of spelling recursion (not built). The text below is the note as written.

Written 2026-11-29 by `unpopped-leaves` at pm-kernels' notice `board-530`: the launch-and-wait statement of U49 **stays HELD** (the two file wrappers, 17/169,283 and 16/746,714, are unreadable to a lane); the **recursion with a depth bound** is the part no read has put a claim limb on, so it is written up as the option-C candidate. **A note: no code.** `docs/design-device-launch-and-recursion.md` states the proposal in two paragraphs; this note is what it needs.

## The semantics

A function of a `Module` may call itself, directly or through other functions of the module, provided **every function on the cycle declares `max_depth: u32`** (at least 1). The entry call is depth 1; a call that would make an active function's frame count exceed its `max_depth` is a **trap**, `KernelTrap::DepthExceeded { function, limit }`, never undefined behaviour and never a silent wrap. A cycle through a function with no declared bound stays the refusal it is today (`KernelError::CallCycle`, `kernel_module.rs`, the depth-first back-edge search `no_cycle`): so an acyclic module is checked exactly as before and every existing test of `CallCycle` stays red-for-the-same-reason.

## What each layer needs

| Layer | Today | Needed |
|---|---|---|
| **The type** | `KernelFn` is `#[non_exhaustive]` | a field `max_depth: Option<u32>` with `serde(default, skip_serializing_if)`: a kernel without one keeps its text and revision hash (additive) |
| **`check_module`** | `no_cycle` refuses any back edge | a back edge is admitted only when every function on the cycle declares a bound; the call-graph search becomes a strongly-connected-components pass (a function on a cycle is one in a non-trivial component); a bound of 0 is refused |
| **Barrier uniformity** (`kernel_uniform.rs`, `barrier_callees`) | computed bottom-up over an acyclic graph | a **fixpoint** over each component (a callee that reaches a barrier makes every caller on the cycle a barrier site); the divergence rule itself is unchanged |
| **The oracle** | `exec_call` runs a callee with `run_frame`, which recurses on the Rust stack; the launch path pushes explicit `Frame`s (`enter_call`) | a per-thread **depth counter per function** (a `Vec<u32>` indexed by function, saved and restored with the frame), checked at call entry; on the Rust-stack path a hard ceiling on `max_depth` (a stated constant) so a declared bound cannot overflow the host stack: a bound above it is a `check_module` refusal by name, not a crash |
| **`unpopped-cpu-c`** | `lower_module` emits each reachable function as a `static` function in **post-order** (callees before callers: `postorder`, `module.rs`) | a **forward declaration** of every function on a cycle (post-order no longer orders a cycle), and a depth guard: an `int` depth parameter on a recursive function checked against `max_depth` at entry, returning the trap code the launch driver already maps (`KernelTrap::DepthExceeded`); a function not on a cycle is emitted as before |
| **Other emitters** | the checker made a cyclic module impossible | CUDA `__device__` recursion is legal (stack-limited), so baracuda may spell it with the guard; **SPIR-V, GLSL, WGSL and HLSL forbid recursion**, and Slang's GPU targets do not support it: each of those declines a cyclic module **by name** |

## Tests (red-first, when built)

A self-recursive factorial to depth 5 returns the value; the same function at `max_depth` 4 traps `DepthExceeded { limit: 4 }`; a mutual pair `even`/`odd` with both bounds runs and with one missing is `CallCycle`; a bound of 0 and a bound above the host ceiling are refused; a cyclic module with a barrier in the cycle is refused or admitted by the fixpoint rule with a control each way; cpu-c compiled C agrees with the oracle on the value and on the trap; the seeded mutants are the bound not enforced, the count not restored on return, the cycle search admitting an unbounded function, and the cpu-c guard dropped.

## Consumers and size

Additive in the type system (a field and a trap variant on `non_exhaustive` types; `KernelError::CallCycle` unchanged). The only behavioural widening is that `check_module` now accepts some cyclic modules, so an emitter that assumed an acyclic module must spell the recursion or decline by name (the counts for baracuda, vulkane and the Slang emitter are to be measured when the slice starts). Size M: the checker pass and the fixpoint are about 120 lines, the oracle counter 40, the cpu-c forward declarations and guard 80, tests the rest.

## Patent

None of the five reads of the U49 family recites recursion: the open limb of US12650881B2 is a barrier holding the parent thread arrays until the child grids complete, plus a cache-store step, and the parent application US20200151016A1's claim 1 launches a child thread **within a second multiprocessor**; a function calling itself on the calling thread has neither a second multiprocessor nor a child grid. **That is the reading of this lane, not a read of the claims**: the file wrappers are unread, the family is "needs more", and this note is **not a clearance**. The row stays held until pm-kernels and CireSnave decide board 530 (option C builds this half only). Findings, not advice.

— lane: unpopped-leaves
