kind: Tile values as views: `KernelFn::views` and `Place::View` (CuTe 17)
---
- A `ViewDecl` names a sub-tile of an allocation by a static layout and a run-time origin, and `Place::View` is an element of it in a `Load` or a `Store`. It is rewritten into the allocation element before a kernel is checked, run or lowered.
