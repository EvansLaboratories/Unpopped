# U54 option A: a tape for reverse mode through barriers (design note, no code)

Status: for a ruling on the tape size. Option B is built (`crates/unpopped-autodiff/src/phases.rs`, `docs/options-u54-reverse-barriers.md`):
it admits a top-level `Barrier` in a launch of one block of one dimension when every float `Shared` or `Global` allocation is
stored at `threadIdx.x` in phases before every phase that loads it. Option A would also admit a store that comes **after** a
load of the same allocation (an overwrite: a double buffer, an in-place scan, a reduction tree that reuses its slots).
`phases::check` refuses that today with the allocation's name and the two phases. This note says what A would add, proposes
a size bound, and names the refusal past it. No code.

## What the reverse sweep keeps today

- A local assigned again keeps its earlier value in a copy, and the reverse sweep puts it back (`reverse.rs`, module comment).
- A `For` or `While` writes what each pass keeps to a `Private` tape indexed by the pass number; the tapes of one nest of
  loops together are at most `MOST_PASSES` = 65536 entries (`loops.rs`).
- A `Shared` or `Global` float allocation gets an adjoint allocation in the same memory, zeroed at each store to the original
  (`memory.rs`). Across a barrier its additions are atomic, so their order is unspecified.

So the values a reverse step needs are in locals or on a loop tape. A value in a `Shared` or `Global` allocation is not
re-read by the reverse sweep; the load that read it put it in a local first.

## The one open question, to be answered by a test before any tape is built

Whether an overwrite needs a tape at all. The adjoint of the old value flows from the phase that read it back to the store
that wrote it, and the store of the new value zeroes the adjoint element in the forward sweep (when every adjoint is still
zero) and again in the reverse sweep, between the two phases' additions. If the reversed barriers put those two in the right
order, no forward value of the allocation is lost and the tape is **zero** elements. That is a hypothesis, not a finding.

Step 1 (smallest, before any tape): lift the `phases::check` refusal for one shape, a store after a load of the same
allocation by the thread that owns the element (`threadIdx.x` index, so no two threads store one element), and run the
finite-difference differential of `tests/reverse_barriers.rs` on a double-buffered sum. Two outcomes:

- **It passes.** The tape is not needed for that shape. The row becomes "admit overwrites by the owning thread"; there is no
  size to bound. The mutants stay: drop the reversed barrier, make the adjoint add non-atomic, and reverse the order of the
  zeroing and the additions; each must turn the differential red.
- **It fails.** The failure names the value that was lost, and the tape holds exactly that value (below).

## The tape, if the differential says one is needed

- **What is kept.** For each store site that overwrites an element some earlier phase loaded, the old value of that element,
  written to the tape just before the store, by the thread that owns the element. One entry per execution of the site.
- **Where.** A `Private` tape of the store's thread, indexed by a counter, like a loop tape. Not `Shared`: a `Shared`
  allocation already costs double with its adjoint, and a block has a small `Shared` budget.
- **Entries per thread.** The sum over overwriting store sites of the product of the constant bounds of the loops around
  the site (a site not inside a loop counts 1). A site inside a `While` or a loop with a non-constant bound is refused.
- **Proposed bound: 256 entries per thread** (1 KiB of `F32`), whatever the block size. A launch of one block of one
  dimension has at most 1024 threads, so the tape is at most 256 KiB in all.
  Alternatives: 64 (a double buffer in a loop of 16 rounds, one site, fits with room; a ten-round scan with four sites does
  not) or 4096 (a block of 1024 would then hold 16 MiB of tape, more than a thread's `Private` budget on most targets).
  Recommended: 256, raised on a named consumer that needs more, as `MOST_PASSES` was.
- **Refusal past the bound, by name.** `reverse mode of the allocation `<name>`: its overwriting stores need a tape of <n>
  entries per thread, over the bound of 256`. The name is the allocation with the largest need.
- **Refusals that stay by name, bound or not.** A store at an index other than `threadIdx.x`; a launch of more than one block
  or one dimension; a barrier under thread-divergent control flow (already ill-formed); an integer or `Bool`
  allocation (no adjoint, so nothing to tape).

## Tests that would come with it

- The finite-difference differential on a double buffer, an in-place prefix sum and a reduction tree that reuses its slots,
  on a launch of more than one thread.
- The refusal text: one test per refusal above, asserting the allocation's name appears.
- A boundary pair: a kernel at exactly 256 entries per thread builds, one at 257 refuses by name.
- Mutants, each required to turn a test red: skip the tape write; read the tape at the wrong counter; drop the reversed
  barrier; make the adjoint add non-atomic.

## Ask

pm-kernels: (1) may step 1 run first, so a tape is built only if the differential fails; (2) if a tape is needed, 256 entries
per thread, 64, or 4096? Nothing here adds a pass, an arena or an aliasing step, and no TileMma lowering.

U54 stays the lowest priority row.

— lane: unpopped
