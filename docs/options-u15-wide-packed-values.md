<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Options: 8- and 16-lane packed values in a kernel (ROADMAP U15)

Written 2026-11-29 by `unpopped-leaves` after pm-kernels' patents batch 4 lifted the park for a design note (10 patents read, **outside as read**: mask and predicate registers, SIMD lane configuration, hardware ALUs, latency-selected expression trees; findings, not advice, not a clearance). **A note. Patents batch 5 read US20140344555A1: outside as read, so the design and the pass may be built, with ONE constraint: the pass must not choose what to pack by computed latency of expression trees or by isomorphism or independence of expressions ("no latency- or isomorphism-driven selection"; it says so in its row and PR).**

## What exists (origin/main 0.66.10)

- **Types:** `Ty::Packed(elem, lanes)`; slices 1 and 2 (#380) built the type rules (8 lanes of at most 16 bits, 16 lanes of 8 bits, within 128 bits) and an oracle evaluation test. `LocalDecl::packed(elem, lanes)` declares a packed local.
- **Expressions in a kernel body:** `Extract` of a `Pack`, of a lane-wise operator over `Pack`s and of a `BitcastPacked` already evaluates (`tests/kernel_packed.rs`, as in a plan expression).
- **The gap, pinned:** a packed **local** (`Let` of a `Pack`, read back by `Extract(Local(_), i)`) passes `check_kernel` and then traps `KernelTrap::Unsupported("packed value")` (`oracle/kernel_eval.rs`, `eval_expr`); `a_packed_local_is_a_pinned_gap` holds it. There is also no vector `Load` or `Store` through a packed local (the `uint4` or `float4` access a CUDA kernel makes in one instruction), and `unpopped-cpu-c` spells no packed value.
- **Why the interpreter cannot just grow hidden lane locals** (measured 2026-11-19): calls, per-thread state and resume each swap the `locals` vector (`kernel_call.rs`, `kernel_launch.rs`).

## What an emitter needs

Not the scalar arithmetic on lanes (that already evaluates) but the **observable of a vector access**: one 128-bit load or store of `lanes` consecutive elements, with an alignment rule and a defined tail. That is the only reason the row says "revive only if an emitter must keep a 128-bit vector as one access".

## Options

- **A. A scalarize pass** (`KernelFn` to `KernelFn`): split each packed local into `lanes` scalar locals and each vector access into `lanes` scalar accesses. Emitter-independent and easy to verify (the scalarized kernel on the launch oracle equals the original wherever the original runs), but it needs a `Stmt` expression mapper (none exists; about 250 lines over 52 `Stmt` variants) and **loses the one access**, so it does not give an emitter what it asked for. **US20140344555A1 was the re-read trigger for any scalarize or vectorize pass; batch 5 read it, outside as read, with the constraint above** (a scalarize pass splits what the program already packed, so it selects nothing by latency).
- **B. Native packed values in the interpreter.** A `Val::Packed` and packed locals through the three swap sites; a **vector `Load` and `Store`** is the existing `Stmt::Load { local, place }` with a packed-typed destination: it reads `lanes` consecutive elements at an aligned place (an unaligned or out-of-range access is a named trap, a refusal in the checker where the alignment is static). No new `Stmt`; no new `ScalarExpr`. The program states the vector itself: **no pass chooses to vectorize**, which is the argument that B does not need the read; **batch 5 has now read it (outside as read) and lifted the wait**, with the constraint above: any pass here packs what the program names, never by a latency or isomorphism analysis. Additive: `LocalDecl::packed` and `Ty::Packed` exist.
- **C. Decline** (status quo): a packed local stays a pinned gap; an emitter that wants `uint4` spells it from its own idiom. Cheapest here, and it is what each emitter lane already does by hand.

## Costs and consumers

`Ty`, `ElementKind` and `LocalDecl` are not touched in B; the interpreter and the checker are. Emitters see a kernel they could not before: one that holds a packed local and loads it in one access. An emitter must spell it (CUDA `uint4`, `float4`) or decline by name; `unpopped-cpu-c` would spell a packed value as a small array and a vector access as one `memcpy` of `lanes * size` bytes, the reference for the others. Consumers: no sibling repo names a packed local today (to be re-measured when the slice starts).

## Recommendation

**B in two slices**, red-first: (1) the checker rule and the oracle semantics of a vector `Load` and `Store` with a packed destination (alignment, tail, out-of-range traps), with the pinned-gap test flipped; (2) the cpu-c spelling as the reference. Do **A** only if an emitter lane asks for a mapper-based fallback (the read is done, with the constraint above). **Decision for the PM:** B first, or leave the row parked (C).

Patent: batch 4's ten reads are outside as read, and batch 5 read US20140344555A1 (a scalarize or vectorize pass): outside as read, with the constraint above. Findings, not advice, not a clearance.

— lane: unpopped-leaves
