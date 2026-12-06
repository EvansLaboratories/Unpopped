# Options note: copy atoms, pipelines and roles (ROADMAP U8, issue #119)

Status: **Q1-Q6 approved as recommended by the PM 2026-11-04 (S2 and S3 scheduled as ROADMAP rows U8b and U8c, not declined); S1 built in 0.44.0 (alignment of the destination is not checked statically: it depends on run-time values).** Closes gap rows 3.8 (async data movement) and 3.9 (pipelines and
roles) of `docs/ir-union-design.md`. U4, U6 and U7 are far enough along (barriers, atomics, the layout algebra, MMA atoms
with their lane tables) that the first slice is unblocked; the rest waits on named things below.

## What exists (read at `origin/main` 77d39bff)

- `Stmt::{Load, Store, Barrier, Fence, Mma, Call, ExternCall}`; `Place::{Logical, Alloc}` (arrays by id, no pointer values,
  decision D-R4-3); `Shared`/`Private` allocations; `BarrierKind` has only `Full`.
- The oracle's resumable evaluator runs a block's threads in lockstep phases between barriers and records a stamp per memory
  access for race detection; a copy that completes *later* than it is issued has no model yet.
- `MmaAtom` has per-lane id tables (`MmaAtom::id(which, lane, value)`) that say which fragment element a lane holds. `ldmatrix`
  and `stmatrix` distribute data to lanes by exactly such a table, so they can reuse the mechanism.
- Nothing for: `cp.async`, commit/wait groups, `mbarrier`, TMA, descriptors, named barriers, stages, roles, schedulers.

## The line between IR and idiom

Row 3.9 mixes two things. **Machine operations** (a copy that completes asynchronously, a barrier object with an expected byte
count) need new statements, because no composition of existing statements has their semantics. **Patterns** (a ring of stages,
producer and consumer warps, a persistent tile loop, rasterization order) are ordinary control flow over those operations plus
`BlockIdx` arithmetic, and a front end recovers them as idioms (`docs/idiom-lifting.md`); an IR node per pattern would freeze one
library's choices (CUTLASS's `PipelineTmaAsync` is not Mojo's). **Recommendation: statements for the first group only; the
second is a documented recipe plus a conformance kernel, not an IR type.** **SUPERSEDED 2026-11-26 by board 500 (Q1 A, Q2 A)**, plan `docs/design-tile-and-schedule-plan.md`, for a schedule's declared parameters; the split for a pattern's control flow stands.

## Slices

### S1, `cp.async` and async groups (recommended first)

`Stmt::CopyAsync { dst: Place, src: Place, bytes: 4 | 8 | 16, zfill: Option<ScalarExpr> }` copies `bytes` from a global-space
place to a `Shared` place for the calling thread; `zfill` (when `Some`) is the number of source bytes actually read, the rest
being zero (PTX `src-size`). `Stmt::AsyncCommit` closes the thread's open copies into a group; `Stmt::AsyncWait { pending: u32 }`
blocks until at most `pending` groups remain. Both new statement kinds are barrier-free (per thread).

*Oracle:* each thread keeps a queue of groups. A copy is **recorded, not performed**; it lands when its group is waited on (or at
the end of the kernel, which `check` refuses as an unwaited copy). A read of the destination before the wait that covers it, or
a second copy into bytes still in flight, is the typed `AsyncRace` trap. That is stricter than hardware (where the early read
returns old or new data) and it is the right strictness for a reference. *cpu-c:* the sequential reference performs the copy at
issue, so commit and wait are no-ops; the differential test is then "kernels that wait correctly agree", and a kernel that reads
early is refused by the checker's ordering rule, not run.
*Checker:* destination in `Shared`, source in a global buffer, `bytes` a legal size, the destination aligned to `bytes`
(the oracle already knows allocation element sizes), `AsyncWait` only after a commit that can reach it on every path.
*Cost:* three statements, one trap, one queue in the resumable evaluator, a cpu-c arm each. One breaking minor.

### S2, `ldmatrix` / `stmatrix`

`Stmt::MatrixLoad { shape, trans, count, dst: Vec<u32> (locals), src: Place }`: a warp-collective load of 8x8 b16 tiles from
`Shared` into per-lane fragment locals, the lane distribution being the one PTX fixes (lane `l` receives row `l/4`, columns
`2*(l%4)..+2` of each tile). Rather than hand-code it, define it as a `MmaAtom`-style lane table in one place and test it against
the same independent source the MMA tables used. `MatrixStore` is the mirror.

**Built 2026-11-15 (U8b, slice 1: `MatrixLoad` only).** `Stmt::MatrixLoad { count, trans, src, dst }`: lane `8t + r` supplies the
address of row `r` of tile `t` (8 contiguous `b16` elements); lane `l` receives, per tile, row `l/4` columns `2(l%4)`, `+1`
(transposed: rows `2(l%4)`, `+1`, column `l/4`). The checker needs a 32-lane subgroup, `count` 1, 2 or 4, a `Shared` source and a
`Private` destination of `2*count` elements of the same 16-bit type. `MatrixStore` is built (slice 2, below). **Sources for the
distribution:** my reading of the PTX ISA's `ldmatrix` section, and, as a second source found 2026-11-15, the TVM project's
`ldstmatrix` tile-primitive documentation (lane `i` holds row `i // 4`, column pair `i % 4`) and NVIDIA's libcudacxx PTX pages
(`.m8n8`, `.x1/.x2/.x4`, `.trans`, `b16` only). **Address rule (lanes `8t..8t+7` own tile `t`):** the baracuda lane (2026-11-16) found it consistent with a working kernel, not the
ISA text: the vendored AWQ `gemm_cuda_gen.cu` (lines 171 to 186, `.x4`) feeds lane `l` the address of row `(l & 15)` at column block `(l >> 4) * 8`,
so lanes 0-7 and 8-15 are rows 0-7 and 8-15 at column 0 and lanes 16-31 the same at column 8, which is lane `8t + r` = row `r` of tile `t`
for tiles laid out that way. That is evidence for the address half, from one kernel; **no source quotes the ISA text for it**, and the
receive half rests on the TVM page above. The test pins both; a device run is the check. This is a standard web search, not a read of the ISA. *Open:* the second lane-table source
(U7's `mma.sp` hold has the same need, a source other than our own memory of the PTX manual); S2 should not start before one is
found, so the two holds are cleared together. *Oracle and cpu-c:* gather and scatter by the table. One breaking minor.

**2026-12-04, primary source read:** PTX ISA 9.5 9.7.16.5.15 (`ldmatrix`) and 9.7.16.5.16 (`stmatrix`), pp. 600-609: the address rule above is
stated (so it is no longer by symmetry for the store), and four consecutive threads handle one row. The order of the columns within
that group is in Figures 107 and 110, images not read here.

**2026-12-04, 8-bit forms built.** Element width picks the shape; `trans` is required. A supplying lane names 16 contiguous
elements, which are a **column** of the matrix. Load (`m16n16`): lanes `16t + i` supply column `i` of tile `t`. Store
(`m16n8`): lanes `8t + c` supply column `c`. **Sources:** the per-thread layouts are PTX ISA 9.5 Figures 108 (p. 604) and
111 (p. 609), read as page images. The figures do not say which thread's address is which column; that is read from CUTLASS
`include/cute/atom/copy_traits_sm100.hpp` and `include/cute/arch/copy_sm100.hpp` at `5c179ede` (facts only, no code copied):
decoding its store traits reproduces Figure 111, and its load traits (undoing the wrapper's register shuffle) reproduce
Figure 108. **Discrepancy:** the PTX address table says eight addresses per matrix; for `m16n16` the CUTLASS layout uses 16
(threads 0-15 for the first tile, 16-31 for the second), and that is what is modelled. Not run on hardware. Not built:
`m8n16` and the `.src_fmt`/`.dst_fmt` and `.s8.s4` expansions.

**2026-12-04, `.s8.s4` built** (`ldmatrix.m8n16`, `count` 1, 2 or 4). The source element type picks the form: an `I4`
`Shared` place, an `I8` fragment, no `trans`. A kernel fills such a place with `CopyAsync` (it cannot `Store` a sub-byte
element there). **Sources:** PTX ISA 9.5 9.7.16.5.15, pp. 601-605: eight row addresses per matrix; Figure 109 (page image)
gives lane `l` row `l / 4`, columns `4 * (l % 4)` to `+ 3`. **Inferred:** Figure 109's caption names 4-bit/6-bit data in
8-bit elements, and it is applied to `.s8.s4` because the shape is the same; the low nibble first order is the one KISS
packs sub-byte buffers in. Address alignment is not checked. Not run on hardware.
**Blocked (pm-kernels, 2026-12-04):** `.b4x16_p64` and `.b6x16_p32`. **Stated:** the source side (PTX ISA 9.5 5.5, Figures 5
and 6, pp. 56-58: 16 elements from the LSB, padding after them). **Not stated for `ldmatrix`:** where an element sits in
the 8-bit result (pp. 601-605 give only the number of padding bits). Figures 198, 200 and 201 (pp. 755-756) state it for
`tcgen05.cp` decompression; no inference is taken from them, since a wrong layout is a silently wrong result. There is also
no raw 6-bit `ElementKind`. The RTX 4070 cannot run these forms (`ptxas` 13.3 rejects them for `sm_89`). Unblocks on a
stated source or a measured run on hardware that executes them.

**Built 2026-11-15 (U8b, slice 2: `MatrixStore`).** `Stmt::MatrixStore { count, trans, dst, src }`, the inverse of the load: lane `l` holds the fragment a load of the same `count` and `trans` would have given it (`src`, a `Private` allocation of `2*count` 16-bit elements) and lane `8t + r` supplies in `dst` the address of row `r` of tile `t` and **writes** that row's 8 elements (tile cell `(r, c)` is, without `trans`, element `2t + c%2` of lane `4r + c/2`; transposed, element `2t + r%2` of lane `r/2 + 4c`). The oracle assembles the tiles when the warp has arrived and leaves each supplying lane its 8 writes, which that lane performs (as ordinary logged `Shared` writes) when it next runs, so a reader that skips the barrier is the usual `DataRace` (or `UninitializedShared`). **Sources, stated honestly:** the data distribution (lane `4r + c/2`, element `c%2`) is the same fragment the TVM `ldstmatrix` page and the mlc.ai layout chapter give for the 8x8 b16 fragment, and `stmatrix` is the documented reverse of `ldmatrix` (libcudacxx PTX page: forms `.x1/.x2/.x4`, `.trans`, PTX ISA 78, `sm_90`). **Not independently confirmed:** that for `stmatrix` too lanes `8t..8t+7` supply the row addresses of tile `t`; it is taken by symmetry with `ldmatrix` (the same open point as slice 1, flagged there). The ISA text itself was not read.

### S3, `mbarrier`, TMA and descriptors (wait for a consumer)

`mbarrier` is a `Shared` object with a phase, an arrival count and an `expect_tx` byte count; TMA is a bulk copy completing on an
`mbarrier` and driven by a **descriptor** (a host-built tensor map: base, dims, strides, box, swizzle, interleave, fill). This is
the part of U8 that needs a value kind the IR does not have (a descriptor operand, which U8 of the roadmap says it brings, plus
pointer values or an opaque handle). It is also the part only sm_90+ hardware runs, so the oracle model would be written
before any GPU evidence exists. **Recommendation: record the design shape (an `mbarrier` as an allocation kind `Alloc{space:
Shared, elem: Mbarrier}`, TMA as `CopyBulk{ dst, desc, coords, barrier }`) and build nothing until a consumer (Baracuda's
sm_90 emitter) asks.** U4's S6b-2 (named barriers) and S7 (`mbarrier`) wait on the same event.

**Built 2026-11-16 (U8c, slice 1: the `mbarrier` object only; TMA and descriptors are not built).** The PM ruled on 2026-11-15 that the IR is the union whether or not an emitter asks, so the "build nothing until a consumer asks" recommendation above is superseded for the object. Four statements, no new allocation kind (a barrier is an element of a `Shared` allocation of 64-bit elements, so `AllocDecl` and `ElementKind` are unchanged, which the recorded `Alloc{elem: Mbarrier}` shape would not have been): `MbarInit { bar, count }`, `MbarArrive { bar, tx }` (`tx` is `arrive.expect_tx`), `MbarCompleteTx { bar, bytes }` (what a bulk copy does as bytes land), `MbarWait { bar, parity }` (`try_wait.parity`). The oracle keeps arrival count, pending arrivals, transaction count and phase in a per-block table beside the element; the phase completes when no arrival is pending and the transaction count is 0. A wait blocks its thread (the scheduler re-runs the statement when the phase has completed); a block where nothing can run is `KernelTrap::MbarrierDeadlock`. Arrive and complete_tx are release-class atomic accesses at `Block` scope and a successful wait is acquire-class, so the existing edge model orders the data a producer wrote before arriving, and a store *after* the arrival stays a `DataRace`. **Not modelled:** `cluster`-scope arrivals and remote `mapa` arrivals, `try_wait` timeouts, `.shared::cluster` state space distinctions, reading the barrier word as data.

**Built 2026-11-16 (U8c, slice 2: the 1-D bulk copy).** `Stmt::CopyBulk { dst, src, elems, bar }` is `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`: a one-thread copy of a multiple of 16 bytes that completes on `bar`. The oracle reads the source (logged global reads), writes the destination at issue (logged `Shared` writes by the issuing thread) and does a `complete_tx` of the byte count (release-class), so the consumer's acquire wait orders it after the data. Landing at issue is one legal schedule of the hardware's "any time before the barrier completes"; the cost is that the *issuing* thread's own read of the tile before the wait is not trapped (a `CopyAsync` traps it as `AsyncRace`). The usual protocol is `arrive(tx = bytes)` by the issuer, then the copy; `complete_tx` ahead of the announcement is accepted (the count dips below 0 within the phase). **Not built:** the tensor-map (descriptor) forms `cp.async.bulk.tensor`, shared-to-global bulk stores, multicast, cache hints; the serial C refuses the statement. The serial C refuses the statements (it runs a block's threads one after another and so cannot block one); that is the first IR statement the reference emitter cannot spell for a reason of principle, not of effort.
**Sources, stated honestly:** the phase/parity rule (a wait on parity `p` passes once the current phase has the other parity, so parity 1 passes on a fresh barrier) is from my reading of the PTX ISA `mbarrier` section as remembered in a web search result in the session; **the ISA text and the CUDA programming guide were not re-read for this slice**, and a second independent source for the exact tx-count and phase-completion rule was not obtained. Treat the semantics as unconfirmed until a Baracuda or Vulkane consumer checks them against a device.

### S4, pipelines, roles, schedulers (no IR node)

Stages are an `Alloc` with a leading stage axis plus S1 groups (`AsyncWait { pending: stages - 2 }`); roles are a branch on
`threadIdx / group` once named barriers exist (S6b-2, above); a persistent scheduler is a `While` over a tile counter with the
swizzle from `layout::swizzle`; stream-K is index arithmetic. Deliverable: one conformance kernel per pattern (a double-buffered
copy-and-sum using S1; later a producer/consumer one), plus a paragraph in `docs/idiom-lifting.md` naming them as the lift
targets. `setmaxnreg` and cluster launch control are launch attributes, not statements; they ride on `LaunchShape` fields when a
backend needs them.

## What this is not

- Not a promise of performance: the oracle and cpu-c prove meaning, not overlap. Whether copies overlap compute is the target
  emitter's and the device leg's business.
- Not a second memory model: `AsyncRace` is a trap in the existing race machinery, not a new consistency level.

## Decisions for the PM

| # | Question | Recommendation |
|---|---|---|
| Q1 | Build S1 (`CopyAsync`, `AsyncCommit`, `AsyncWait`) now | **Yes**, one breaking minor |
| Q2 | Is the oracle's "read before wait is a typed trap" the right strictness | Yes (hardware returns either value; a reference should not) |
| Q3 | S2 (`MatrixLoad`/`MatrixStore`) | Hold until a second lane-table source is found; clear with U7's `mma.sp` hold |
| Q4 | S3 (`mbarrier`, TMA, descriptors) | Design shape recorded above; build when Baracuda's sm_90 emitter asks |
| Q5 | S4 as recipes and conformance kernels, no IR node | Yes (**SUPERSEDED 2026-11-26 by board 500 (Q1 A, Q2 A)**, plan `docs/design-tile-and-schedule-plan.md` for schedule parameters) |
| Q6 | Version | PM allocates at the gate (S1 is a new exhaustive `Stmt` variant set, a breaking minor) |

## Build order, once approved

1. S1: statements, serde and text form, checker (placement, size, alignment, group ordering), tests naming each refusal, a
   mutant per check.
2. S1: oracle queue and `AsyncRace`; cpu-c arms; differential tests for correct kernels, trap tests for early reads.
3. S4 conformance kernel (double-buffered copy-and-sum) over S1.
