<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Memory-model proxies: what the PTX text says and what is already built (ROADMAP U51, PM Q11 ruled A after this reading)

Written 2026-11-29 by `unpopped-leaves`. Source: the PTX ISA 9.5, sections 8.6.1 (strong proxy accesses), 8.7 (morally strong operations), 9.7.10.28.2 and 9.7.17.4 (the async proxy), and the `fence`/`membar` instruction (the `.proxykind` and uni-directional forms), read from the published HTML on 2026-11-29. **Options and a reading: no code.**

## What the text says

- Four proxies: generic, async, tensormap, fabric. "Strong modifications through generic-proxy, async-proxy, tensormap-proxy, fabric-proxy eventually become observable by strong accesses to the same location performed via a different proxy in that list" only at system scope, or at gpu scope **if the proxies are the async and the generic one** (8.6.1).
- "Two operations are said to be morally strong relative to each other if ... both are performed via the same proxy" (8.7): a cross-proxy conflict with no ordering is a data race, which is why a proxy fence exists at all.
- `fence.proxy.proxykind` is **bi-directional**, takes effect within one thread and has no scope; `.proxykind = { .alias, .async, .async.global, .async.shared::{cta, cluster} }`, and with a state space "the memory ordering is limited only to operations performed on objects in the state space specified". The **uni-directional** forms (`fence.proxy.to::from.release.scope`, `.acquire.scope [addr], size`, `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster`, `.acquire.sync_restrict::shared::cluster.cluster`, the `.tensormap::generic` and fabric forms) do have a scope and "can form a release sequence that synchronizes with an acquire sequence that contains an `.acquire` proxy fence".
- "The completion of a `cp{.reduce}.async.bulk` operation is followed by an implicit generic-async proxy fence", and the same for `wgmma.mma_async` (9.7.10.28.2, 9.7.17.4).

## What is built (origin/main 0.66.6)

`Stmt::ProxyFence { space: MemorySpace }` (the bi-directional async fence); the oracle tracks, per `Shared` allocation element, a generic write not yet fenced and traps `KernelTrap::MissingProxyFence` when an async-proxy read (`Wgmma` and `Tcgen05Mma`: the two statements that call `require_proxy_fenced`; a copy statement does not) meets one; an async operation's completion is its own fence the other way; `check_kernel` admits only `Shared`. So the ruling's "a `proxy` field on `Fence` and the async versus generic ordering rule in the oracle" is **met by `ProxyFence` and `MissingProxyFence`**, not by a new field on `Fence`; the ROADMAP row said "scheduled: reading first" and is corrected with this note.

## What the text has that is not built

| Form | In the IR today | Cost to build |
|---|---|---|
| `.async.global` (a generic **global** write then an async read of it) | refused: `ProxyFence` takes `Shared` only | additive: admit `Global`, and track unfenced generic writes per global buffer element (the oracle tracks shared allocation elements only) |
| the opposite hazard (an async-proxy read then a generic write of the same bytes) | not modelled (the `ProxyFence` doc says so) | additive oracle rule; stricter on kernels it has not trapped before |
| `.async.shared::cluster` and the uni-directional `release`/`acquire` forms with a scope | none | **breaking**: `ProxyFence` gains a direction, a scope and a `sync_restrict` (a field added to an exhaustive `Stmt` variant); the oracle's cluster sync model gains a proxy dimension |
| `.alias` (a generic-to-generic fence for virtually aliased addresses) | none | the IR has no virtual aliasing, so there is nothing for it to order: a **no-op**, build it only when an address model that aliases exists |
| `.tensormap::generic` | none | **held**: it orders a tensor-map object, and the patent conditions on record forbid a tensor-map object in the IR |
| fabric proxy (`.generic::fabric`, sm_100 and later) | none | **held**: no IR model of a fabric (multi-node NVLink) memory exists |

`Stmt::ProxyFence` appears in files at each repo's origin/main (fetched 2026-11-29; control: files naming `Stmt::Assume` at the same refs): baracuda 2 (control 2), bonefish 2 (1), vulkane 4 (12), openclownfish 0 (2), fishstringer 4 (2), rockfish 2 (2), fuel 0 (0), Unpopped 14 (9). A change to the variant is a breaking release for those, so it batches with the next one.

## What the uni-directional scoped forms depend on (measured, 2026-11-29)

The IR **has** a cluster scope and cluster dimensions: `Scope::Cluster` is named in 4 files of `crates/unpopped/src` at origin/main (control: `Scope::Block`, 8 files), `Place::ClusterPeer` in 7, and `LaunchShape::cluster` is a field (`exec.rs`); `check_kernel` already refuses a `Cluster` fence or atomic in a launch with no cluster dimensions. What it does **not** have is a **proxy dimension on the release and acquire edges**: the oracle's atomic and fence state is keyed by `(MemoryOrder, Scope)` (`ThreadCtx::site`), so a `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` that "can form a release sequence that synchronizes with an acquire sequence that contains an `.acquire` proxy fence" has nothing to form it on, and a `sync_restrict` space restriction has no field. The uni-directional forms therefore depend on (1) a proxy kind on the sync edges in the oracle and (2) a `ProxyFence` that carries a direction, a scope and a restriction (a breaking change to the variant). They batch with the next breaking release **when (1) exists**; nothing is built now.

## Recommendation

Build the two **additive** rows when asked, in this order: `.async.global` (admit `Global` and track it; one slice) and the opposite hazard (one oracle rule). Batch the uni-directional forms into the next breaking release only if a consumer needs a cluster-scope proxy release/acquire (TMA multicast kernels would). Record `.alias` as a documented no-op, and hold tensormap and fabric by the existing conditions. **Decision for the PM:** which additive slices to schedule, and whether the uni-directional forms are wanted before a consumer asks.

Patent: reads of public ISA text and no code; the tensormap row is held by the patent conditions already on record (no tensor-map object). Findings, not advice, not a clearance.

— lane: unpopped-leaves
