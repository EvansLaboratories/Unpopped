# A `Return` before a barrier: what the checker admits, and what each target does with it

ROADMAP U41. **Doc and test only; the checker is unchanged.**

`check_kernel` admits `if (c) return;` before a `Barrier` (and before a collective whose scope is not `Subgroup` with a
lane-divergent guard; that case is refused since U63). A `Return` is not poison in `kernel_uniform.rs`; this is pinned in
`tests/kernel_warp_uniform.rs`, and the C-family walker relies on it for the early-return-then-collective kernels it lifts
(`if (row >= nrows) return;` then a warp shuffle). **Admitted means the checker accepts; it does not mean every target runs it.**

| Target | A thread that returned before a `Block` barrier | Where it is pinned |
|---|---|---|
| Checker (`check_kernel`) | admitted | `tests/kernel_warp_uniform.rs`, `kernel_return_with_barrier_refused.rs` |
| Oracle (`run_launch`) | traps `KernelTrap::BarrierMismatch` when a thread that has finished shares the barrier's group with threads waiting at it | `tests/kernel_barriers_run.rs` `a_thread_that_returns_before_a_barrier_strands_its_peers` |
| `unpopped-cpu-c` (serial C) | **declines by name**: "a Return in a kernel that has a Barrier". Ending one thread would have to skip the barrier sites after it, which the split thread loops cannot spell | `crates/unpopped-cpu-c/tests/kernel_return_with_barrier_refused.rs`; the same kernel gets all three answers in one test |
| CUDA (PTX) | not decided here. PTX 9.5 says `bar.sync` is `barrier.sync.aligned`, and an aligned barrier in conditionally executed code is undefined unless every thread of the CTA evaluates the condition identically. The ISA text does not say that threads which exited count as arrived (it says so only for `sm_6x` and below, in a note on warp convergence) | the emitter lane owns the choice |
| SPIR-V / GLSL | not decided here; ROADMAP U41 records them as undefined or deadlock-prone in non-uniform control flow, which this page has not re-read against their specifications | the emitter lane owns the choice |

**What each emitter lane owes:** spell it, decline it by name, or rely on exited-threads-arrive and say which. Only the
oracle and the serial C live in this repository, and both are pinned. A lane that spells it needs a differential
against the oracle on a kernel whose returning threads are a strict subset of the block, because the oracle will trap.

**Why the oracle traps:** it is the reference for what a well-defined kernel means, and a barrier some of the threads
never reach has no defined meaning there. That is a statement about the oracle, not a claim about any device.
