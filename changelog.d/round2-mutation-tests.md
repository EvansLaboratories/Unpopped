kind: test
---
A mutation pass over the checker and interpreter rules added since the first audit (pointer comparison, `.spcompress`, `mbarrier.arrive_drop`, the bulk prefetch) found rules no test depended on. Each now has a test whose failure names the rule: the spcompress refusals are matched by their own message instead of "any error", a dropped arrival is shown to publish what its thread wrote and to complete a phase, and the prefetch's source space and size are pinned.

The pointer group's checker rules (pointer arguments, pointer parameters, the cluster-shared `Peer` expression, shared pointer arrays, struct pointer fields) had tests that accepted any error; each rule is now pinned by its own message on a kernel that otherwise checks, and pointer equality is pinned across allocations and across blocks.

The integer source C (`Reduced(0) + Input(i)`) now has tests for its index bounds, its left-hand side and a rank-1 `[N]` C, and a `static_cast` in a loop bound is pinned against calls whose names merely begin like it and calls inside a cast.

The block-level tile program (lowering and checker) is pinned for subtraction, a masked load's fill value, and the refusals of a non-`f32` store, non-`u32` offsets and a mask that is not a predicate.

The 1-bit tile multiply (`B1` `TileMma`) is pinned for its atom picker (shape, operation, name, operand shapes) and for 32-bit wrap of the accumulated sum.
