kind: Fixed
---
The kernel oracle evaluates a `Bitcast` or an integer `Cast` of an `F16` or other narrow float, including inside integer arithmetic, so a kernel packing two `F16` values into one `U32` runs.
