kind: a narrow `CoordInt` wraps at its type's width, now stated and tested
---
`CoordInt(axis, T)` at `I8`, `I16`, `U8` or `U16` (0.162.0) is the coordinate while it fits `T` and wraps at `T`'s width past it, the oracle's rule for
every integer value (coordinate 200 at `I8` is -56; 300 at `U8` is 44). The leaf table and the `Lowering::coord_int` seam doc say so: an emitter spells
the wrapped value or declines. `unpopped-cpu-c` spells the narrow `ConstInt` and the integer arithmetic; it has no `coord_int` seam, so any `CoordInt`, narrow or
wide, is declined there by name. Tests: coordinate 100, 200 and 255 at `I8` and `U8`, 300 at `U8`, and the wrap of `I16` addition, `I8` multiplication and
narrow subtraction. Comments that listed the old four leaf types now say a narrow leaf exists and the cast route in the converter is kept.
