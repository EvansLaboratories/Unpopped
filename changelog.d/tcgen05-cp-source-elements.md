kind: Fixed: the tcgen05.cp oracle with 16-bit sources
---
Fixed: the interpreter's unicast `tcgen05.cp` read a source of 16-bit elements at the wrong offset and stopped with a panic. It now copies the same bytes for a source of two-byte elements as for one of four-byte elements.
