kind: the walker lifts `__powf` and `NAN`
---
`__powf(x, y)` lifts as the approximate `Exp2` over `y * Log2(x)` (CUDA defines it as `__exp2f(y * __log2f(x))`, so a negative base is NaN), with no fast-math spelling recorded; C's `NAN` lifts as `CUDART_NAN` does, at F32 or F64 compute. Tested on the reference oracle, not on a device.
