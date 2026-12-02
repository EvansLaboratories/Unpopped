<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Design: a resident-block scheduler for the launch oracle (ROADMAP U76)

Written 2026-11-28 by `unpopped-leaves` (pm-kernels' build order: "U76: design note first"). **Design only: no code.** Model reason, not demand: a sequential interpreter has
no notion of concurrent residency (the row's own words; `oracle/kernel_launch.rs`, "The oracle limit on forward progress between blocks").

## What exists (origin/main 0.65.2, read in `oracle/kernel_launch.rs`)

`launch_checked` builds one `BlockState` and one `BlockMem` per block and then **loops over the blocks in index order**, each advanced by `advance(..)` to its end or to a `Device`
(or `Cluster`/`System`) barrier stop (`BlockStop::Wait`); a barrier makes every block resident and `release_devices` is the rendezvous. A block that spins on a flag a **later**
block sets therefore never completes: through an acquire-class atomic it is `KernelTrap::CrossBlockWait` (the `edges.acquired` detector), through a `Relaxed` one it is `StepLimit`.
The thread-level machinery already stops and resumes a thread at a barrier (`kernel_resume::Stop`, `Status::{Runnable, Waiting, ...}`), so a block **can** be suspended mid-run.

## What is added: a scheduler that keeps every block resident and switches at *schedule points*

- **Schedule points** are the statements through which blocks can observe each other: an atomic (`AtomicRmw`, `AtomicCas`), a `Fence`, a `Device`/`Cluster` wait, and the **load of an atomic spin** (an acquire or a relaxed atomic load in a loop). Between two schedule points a block's accesses are plain and are not preempted, so no interleaving is introduced inside straight-line code (the oracle's race detector already reports conflicting unsynchronised plain accesses across blocks; that is unchanged).
- A new thread stop `Stop::Yield` and block stop `BlockStop::Yield` return control to the scheduler at a schedule point **after** the statement has run.
- `launch_checked` gains a scheduler loop beside the existing sequential one: it picks the next **runnable** resident block with a **seeded** generator (`Scheduler::Seeded(u64)`), runs it to its next stop, and repeats until every block is `Done`. The existing sequential order is `Scheduler::Sequential` and **stays the default**: `run_launch`, `run_launch_lenient` and every current test pin it, byte for byte. The option is a new entry (`run_launch_scheduled(k, args, Scheduler)`) or a `Leniency` field; **additive**.
- **Determinism:** a seed fixes the interleaving, so a failing interleaving is reproducible by its seed; running a kernel under several seeds explores interleavings (a randomised search, **not** exhaustive model checking, and the note says so).
- **Deadlock:** when every unfinished block has yielded `N` consecutive times from the same spin with no memory change, the scheduler reports a typed trap (`KernelTrap::NoProgress { blocks }`, `non_exhaustive`) instead of running to the step limit; `CrossBlockWait` keeps meaning the sequential order's limit.

## What it admits and what stays out of scope

Decoupled look-back scans, persistent work queues and stream-K fix-up waits (the U76 examples) run to a result under any seed that lets the producer block progress; a kernel that is **wrong** (a wait with no producer) reports `NoProgress`. Out of scope: relaxed-memory reorderings (the oracle's memory model is the existing one, sequentially consistent between schedule points with the C++ order rules at atomics and fences), preemption inside straight-line code, and fairness guarantees beyond "every runnable block is eventually picked by the seeded generator".

## Tests (red first)

A producer/consumer pair across two blocks (block 0 spins on a flag block 1 sets): `CrossBlockWait`/`StepLimit` under `Sequential` (the control: the old behaviour is unchanged), the right result under a seeded scheduler, the same bytes for the same seed, a deadlocking kernel reports `NoProgress`, and the whole existing launch suite is unchanged by default. Mutants: the scheduler always picks block 0 (the pair deadlocks), the yield after an atomic dropped, the seed ignored.

## Built (2026-12-02), and what differs from the above

The entry is `run_launch_scheduled(k, args, seed, max_steps)`. The schedule points are `AtomicRmw`, `AtomicCas` and `Fence`; a plain load is not one, and a `Device`/`Cluster` wait already returns to the scheduler. `NoProgress { blocks }` is built differently from the sketch: once every running block has yielded 1024 times, the arguments, `Shared` and `Private` arrays, locals and statuses are compared with those a window earlier, and equal states trap. A spin that changes any of them (a retry counter) still ends at `StepLimit`. The comparison samples the state: a state that changed and returned within one window would also trap.

## Patent

An evaluation strategy of the reference oracle: no hardware, no statement, no patent read claimed. Findings, not advice, not a clearance.

— lane: unpopped-leaves
