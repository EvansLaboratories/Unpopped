<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: the in-flight hazard of a `CopyBulk` source needs a deferred-read model (ROADMAP U51, deferred)

Written 2026-11-29 by `unpopped-leaves` at pm-kernels' ruling (`u51-preflight-read`): the hazard was **not dropped**, it was **deferred with this design row**. **A note: no code.**

**Status: B is built**, with one change from the text below: the mark is retired when a thread of the issuing block **completes a wait** that covers the copy, not at the phase flip. The oracle's copy is instant, so the phase of a one-thread arrive-and-copy flips at the copy itself and a retire there would never trap. The happens-before half needed nothing new: the read logged at issue is released by the barrier, so an unordered write by another thread is already a `DataRace`.

## The hazard

A `CopyBulk` is `cp.async.bulk`: an **async-proxy read** of a global source, completing on an `mbarrier` through `complete_tx` (PTX ISA 9.5, 9.7.10.28.2: the operation is performed in the async proxy; its completion is followed by an implicit generic-async proxy fence). A generic write to the source range **after the copy is issued and before it completes** conflicts with that read (8.7.1), exactly as a write to a `wgmma` tile before its `WgmmaWait` does (#559) or to a `tcgen05` tile before its commit (#566).

## Why it cannot be a trap in today's oracle

`Machine::copy_bulk` (`oracle/kernel_mbar.rs`) **executes the copy instantly**: it reads the source (`read_source`), writes the destination elements and completes the transaction bytes (`complete_tx`) inside the one statement. The window between issue and completion is **zero**, so there is no step at which a generic write could run while the read is "in flight": a trap there would be vacuous (symbol-grep at origin/main: 0 in-flight marks in `kernel_mbar.rs`, control: `kernel_wgmma.rs` and `kernel_tcgen05.rs` carry them). The happens-before half (#566's successor: the completion of a read is a logged read) needs the same thing: a completion event that is **later** than the issue.

## Two options

- **A. Defer the read to the barrier's completion.** `copy_bulk` records the copy (source range, destination, barrier) and performs the read and the landing when the barrier's phase completes (when the pending arrivals and the transaction count reach zero), the way hardware would. **Catches** both halves exactly: a source write between issue and completion changes what the copy lands (a real, observable race the oracle can then report as `DataRace` against the completion read), and the in-flight mark is the interval itself. **Changes every `CopyBulk` kernel:** the destination bytes now land at the completion, not at issue, so any test or fixture that reads the destination before the barrier completes (and relies on the instant landing) changes output or traps (to be measured at the start of the slice: files naming `CopyBulk` in `crates/unpopped/tests` and the fixtures, with the cpu-c and consumer agreement tests as the cost that matters). **Cost:** a pending-copy table per block (one entry per issued, uncompleted copy), a hook at the barrier's phase completion, and a rule for a copy whose barrier never completes (a trap at the end of the block, like `AsyncUnwaited` for `cp.async`).
- **B. A shadow in-flight mark on the source range while the oracle still copies at issue.** Keep the instant copy and its output, and **mark** the source elements in flight from issue until the barrier completes (the same `inflight` counter `wgmma` and `tcgen05` use, retired at the completion). **Catches** the schedule-dependent half (a generic write while a copy's barrier is still open traps `WriteToInFlightAsyncRead`) and, with a completion-time read at the retire, the happens-before half. **Changes nothing that runs today**: no destination byte moves, no existing output changes; a kernel that stores to the source before its barrier completes (legal today because the oracle's copy already happened) newly traps, which is the point. **Misses** one case A catches: the value the copy lands is the value at issue, so a racy write is reported, never reflected in the data. **Cost:** the existing per-element counter and one retire hook at `complete_tx`/the barrier's phase flip; no pending-copy table.

## Recommendation

**B first.** It is additive, it changes no existing output, it reuses the machinery #559 and #566 built, and it catches the hazard an author can actually write (a store to the source before the copy's barrier completes). Build A only when a test needs the destination to reflect a racy source write (none does today). The retire hook needs one fact B must establish first: **when a bulk copy completes** in the oracle's barrier model (the phase flip of its `mbarrier`, with the arrivals counted), since the copy is today complete at issue; that is the one design question the slice answers before any code.

Patent: a bookkeeping rule in the test oracle over public ISA text; the proxy-fence notes of patents batches 3 to 6 hold nothing on it. Findings, not advice, not a clearance.

— lane: unpopped-leaves
