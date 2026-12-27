kind: refactor: smaller optimizer cost table (U39 slice AY)
---
The optimizer cost function hands its binary and unary cases to two functions, each an exhaustive match over its op enum. Every cost is unchanged.
