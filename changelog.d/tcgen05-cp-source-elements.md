kind: Fixed: the tcgen05.cp oracle with 16-bit sources
---
The interpreter's unicast `tcgen05.cp` copies a source of two-byte elements (`u16`, `f16`, `bf16`) as the same bytes as a source of one-byte or four-byte elements.
