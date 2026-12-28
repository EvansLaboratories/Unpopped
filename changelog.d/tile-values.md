kind: **BREAKING**: `Stmt::TileBind` and `Place::Tile`, tile values (bind, slice, `local_tile`, exact-fit partition, recast)
---
A tile declared in `KernelFn::tiles` is bound once, from an allocation or from another tile, and read and written through `Place::Tile`; a tile nothing binds owns a `Private` array. `KernelFn::resolve_aggregates` lowers both, so the checker, the interpreter and `unpopped-cpu-c` see none; an emitter needs a match arm that declines an unlowered `Stmt::TileBind`. Tilings and partitions are exact-fit only. Design and limits: `docs/design-tile-values.md`.
