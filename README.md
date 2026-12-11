# Unpopped

A vendor-neutral kernel generator, and the vocabulary it generates against.

Unpopped takes a neutral description of an operation and emits a kernel for
whichever target you point it at. The generator, the intermediate
representation, and the classifier vocabulary are device-agnostic; the code that
knows about a particular device lives behind a trait.

The dependency only ever points one way. Device and backend crates depend on
Unpopped. Unpopped depends on no backend, no driver, and no vendor crate.

## Crates

| Crate | Status | What it is |
|---|---|---|
| [`unpopped`](crates/unpopped) | published (version: crates.io) | The generator: the neutral IR, the transform pipeline, the `Backend` and `Compiler` traits, a portable-C99 reference backend, and the CPU oracle. |
| [`unpopped-vocab`](crates/unpopped-vocab) | published (version: crates.io) | The driver-free classifier vocabulary: dtype hierarchy, `DeviceRepr`, dispatch tags, the `StructureKey` classifier key, dispatch tables. |
| [`unpopped-autodiff`](crates/unpopped-autodiff) | not yet released | Forward- and reverse-mode automatic differentiation of kernels, as a source-to-source transformation. |

## Emitters

Unpopped is becoming **a standard with a normative reference emitter per
target**. Each emitter is its own crate implementing `unpopped::Backend`; none of
them live inside the core.

**That split has landed.** The core crate holds no emitter: `cargo test -p
unpopped` builds with no emitter in its dependency graph. Cross-emitter evidence
lives in `unpopped-conformance` so no emitter dev-depends on a sibling.

The in-tree reference emitter is **published** — `unpopped-cpu-c` has been on
crates.io since 0.1.0 (2026-08-19). `unpopped-slang` (published 0.1.0 to 0.35.4)
moved to Vulkane as `vulkane-slang-emit`; this repository no longer contains it. They were held back once on the argument that a
`Backend` trait known to be moving would hand a third party breaking changes;
the hold was lifted four days later and the history is in
[`docs/deferred.md`](docs/deferred.md) §A.

| target | crate | owner |
|---|---|---|
| CUDA | [`baracuda-cuda-emit`](https://github.com/ciresnave/baracuda) | Baracuda |
| CPU (C99) | `unpopped-cpu-c` (in-tree, published) | Unpopped |
| Slang | [`vulkane-slang-emit`](https://github.com/ciresnave/vulkane) (moved from `unpopped-slang`) | Vulkane |

A project that originates an emitter may keep owning it — Baracuda's CUDA
emitter is theirs, and stays theirs. The umbrella exists so a third party
looking for an emitter has one place to look, not to take ownership away from
the people who wrote them.

Note that this reverses an earlier promise. Previous revisions of this file said
the `unpopped-*` namespace was reserved for Unpopped's own crates specifically
so that a third-party backend would never have to ask permission for a name.
That is no longer the intent, and anyone who read it that way should get in
touch rather than discover the change in a name collision.

## Status

Pre-1.0 and moving. Pin exact versions.

The `Backend` trait in particular is expected to change. Two gaps remain, both
raised by the Vulkane review, and both wanted by a SPIR-V backend rather than by
a source-emitting one: it carries no structured binding/ABI manifest, and its
artifact type is source text rather than an arbitrary word stream. They are
deliberately being made pre-1.0 so they can land without a major bump — expect
more than one breaking `0.x`, not a single batch that must be complete before
anything ships.

> **Attribution note (2026-08-19) — these are the editor's position, not an
> external requirement.**
>
> These two were recorded from `be8a04e` (2026-08-06, **pre-extraction**) as
> *"the Vulkane review's #1/#2"*. **All three plausible parties have since been
> checked, independently, and none raised them:**
>
> | party | consumes `unpopped`? | has the stake? | raised it? |
> |---|---|---|---|
> | Vulkane | no | no | no record |
> | Fuel | no | plausibly, via a SPIR-V backend | no record — and against their own filed-outreach convention |
> | Baracuda | **yes** | **yes** | **no** — "a consumer *with* the stake, but I didn't speak them" |
>
> The likeliest reading is that **there was never an external requester**, and
> that Unpopped's own design judgment was recorded as someone else's ask.
>
> **The engineering is untouched by that** — a backend emitting a word stream
> rather than source text genuinely needs both, and that stands on its merits.
> **What changes is the category.** A design judgment recorded as an external ask
> stops being arguable: a position invites pushback, a requirement gets scheduled
> around. That misattribution then did real work — it became the stated trigger
> for holding the emitter publish, which stranded three cross-backend tests
> downstream.
>
> So they are recorded here as the editor's position, held for the technical
> reasons given, **open to challenge**. That is a stronger artifact than a
> citation nobody can produce.
>
> Rule, owed to Fuel: **a citation naming a party must be checkable *by that
> party*.** Confirm a cross-project attribution at the source before it hardens
> into a premise. This one survived thirteen days, three files, two projects and
> a repo extraction, and broke on first contact with any of the three.
**The `cuda:`-prefix defect is fixed, and shipped in `0.2.0` (2026-08-15).**
Earlier revisions of this file described it as open long after it was fixed, and
the correction mattered: it was being reported upward as a live blocker on a
three-project chain.
`ArchSku` no longer determines the target: `structure_key` takes
`impl Into<TargetId>` over an open target namespace validated per KISS §6.8
(grammar and charset here; each namespace's capability vocabulary stays with its
maintainer), and `Backend::supports_dtype` takes a `TargetId`.

Two honest caveats on that:

- **It is still true of published `0.1.0`,** which remains on the registry.
  Every structure key `0.1.0` produces claims a CUDA target, and it is
  schema-visible in that wire format. If you are pinned to `0.1.0` this still
  affects you — **upgrade to `0.2.0`**, which requires `unpopped-vocab` `0.3.0`.
- ~~**One residual is real in-tree:** `JitRequest::arch` is still typed
  `ArchSku`.~~ **Closed** — `JitRequest::target` is a `TargetId`, so the request
  path can now name a non-CUDA target. It was an API-expressiveness gap rather
  than a wire-format or cache-soundness one (the key and artifact identity were
  already target-neutral), which is why it could land after `0.2.0` instead of
  blocking it. Landed in `0.3.0`.

> **What is and is not verified.** The semantics of `mbarrier`, `wgmma`, `tcgen05`, `CopyBulk` and named barriers (`bar.sync`/`bar.arrive`) are modelled from recalled PTX with no second source and have not run on hardware. Each is an oracle model, not a hardware-verified statement. The development GPU here is an RTX 4070 (sm_89), which cannot run `wgmma` or TMA bulk copies (sm_90) or `tcgen05` (sm_100); verifying them takes an sm_90 part (H100/H200) for `mbarrier`, `wgmma`, `CopyBulk` and named barriers, and an sm_100 part (B200) for `tcgen05`. `mbarrier` and named barriers would also run on sm_89 for the parts of the model that do not touch TMA or `wgmma`, but no such run exists yet.

## History

The crates here carry their original commit history from Baracuda, but git
exposes it in a non-obvious way — `git log -- crates/<crate>` will show you only
the merge. See [docs/history.md](docs/history.md) for how to read it, and why
commit SHAs do not match Baracuda's.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

## Deferred work

[`docs/deferred.md`](docs/deferred.md) is the register of everything knowingly left undone — with the reasoning and the unblocking trigger for each. Several entries are deferred *because doing them naively is worse than not doing them*; that reasoning is not recoverable from the code.
