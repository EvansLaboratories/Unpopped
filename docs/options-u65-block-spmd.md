<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: `ProgramModel` and the `BlockSpmd` lowering (ROADMAP U65)

Written 2026-11-29 by `unpopped-leaves` at pm-kernels' [TASK] `e20-and-the-rest`: **the design note now, no code; the patent read comes first** (a sub-lane read, routed by pm-kernels: it is in the patents batch with US12650881B2's spec read, U48(a) and U15). Source: `docs/options-u3-remainder.md` R4 (D6 ruled that `BlockSpmd` lowers to `ThreadSpmd` inside Unpopped; "when a consumer needs it" stays the rule, re-dispositioned 2026-11-26 as unblocked work ranked lower).

## What the model is

`ThreadSpmd` (the kernel layer today): the program is one thread's; it reads `threadIdx` and the grid. `BlockSpmd` (Triton's): the program is one **block's**, its values are **tiles** (`tl.load` of a `[BM, BK]` tile, `tl.dot`, `tl.sum` over an axis, `tl.arange`, a mask), and the compiler decides which thread holds which element. A lowering is the compiler's job: assign each tile a **layout** (which thread owns which element), turn element-wise tile ops into per-thread ops, turn a cross-element op (reduce, broadcast, transpose, `dot`) into a shared-memory exchange and a barrier, and turn a tile load or store into per-thread addresses.

## What exists to lower to

- The thread layer: scalar locals, `Load`/`Store` through places, `Barrier`, `Collective`, `Shared` and `Private` allocations, `Mma`/`Wgmma` and the opaque tile statements (`MemorySpace::Tile`, `TileLoad`, `TileMma`, `TileFill`, `TileStore`, ROADMAP T2): the target of a `dot`.
- `KernelFn` is `#[non_exhaustive]`: a `program_model` field is additive (`#[serde(default)]`, omitted when `ThreadSpmd`). `ScalarExpr` is exhaustive: **no new expression node** is wanted; a tile op must not be a `ScalarExpr`.

## Options

- **A. Declaration only** (R4's recommendation): `KernelFn::program_model` with the one value `ThreadSpmd`, so a kernel states its model. Additive, small, builds nothing a consumer needs, and the lowering stays out. Reversible.
- **B. A separate `TileProgram` type, its own checker, a reference interpreter on arrays, and `lower_block_spmd(&TileProgram) -> KernelFn`** (additive: a new module, no existing enum touched). The lowering has these pieces: (1) a **layout assignment** (one blocked layout per tile shape, `BM x BN` over the block's threads; no layout conversion in the first slice, so a `trans` or a reduce along a differently-laid-out axis is declined by name); (2) element-wise tile ops and `where` become per-thread statements; (3) `sum`/`max` over an axis become a `Shared` tree reduction with a `Barrier` (the order of the tree is part of the answer and is stated); (4) `load`/`store` with a mask become `MaskedLoad`/`MaskedStore` with per-thread coordinates; (5) `dot` becomes `TileMma` on opaque tiles or declines. **Verification:** the lowered kernel run on the launch oracle must equal the `TileProgram` interpreter on every case (a differential, as the layout algebra's tests do), and each decline is a named refusal with a control.
- **C. Lower in the consumer** (a Triton frontend lane writes both the parse and the lowering): leaves Unpopped a declaration only (A). Cheapest here, but it is the position D6 reversed ("`BlockSpmd` lowers to `ThreadSpmd` inside Unpopped").

## Costs and consumers

No emitter changes in A or B (the output is an ordinary `KernelFn`); every emitter that lowers a kernel lowers the result. A is under 40 lines. B is the size M the row names (the layout assignment and the reduction are most of it); each decline in the first slice is a row for later.

## Recommendation

A now (it needs no read: a field), B **after the patent read**, as a sub-lane's first slice: layout assignment for one blocked layout, element-wise ops, masked load and store, and an axis `sum` with a stated tree order, differential-tested; `dot` and layout conversion declined by name. Do not build B before the read. **PM ruling on patents batch 4 (2026-11-29): the design note now; code only after a SECOND independent read of the block-level-program-model class. Batch 5's second read found US8321849B2 (Nvidia, PTX virtual architecture, active, expires 2031): NEEDS MORE, so U65 CODE STAYS HELD (design note only); the PM weighs the wider point (the shipped per-thread kernel IR maps on that patent's face; its specification is unread).**, and then only the additive `KernelFn::program_model` and a thread-loop lowering. batch 4 read US20190278593A1 (a polyhedral representation of the DAG): **outside as read x1; the class is not cleared**, and the PR that carries code must say exactly that.

## Patent

The read is routed (pm-kernels, the patents batch). The row's view: a thread-loop serialisation of a block-level model describes no hardware mechanism, and nothing is charted yet. **No read exists for this row; this note builds nothing.** Findings, not advice, not a clearance.

— lane: unpopped-leaves
