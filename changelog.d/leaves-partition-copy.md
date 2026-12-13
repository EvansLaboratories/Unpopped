kind: `TiledCopy::exact`, a partition copy that covers its tile exactly (CuTe 27)
---
- `TiledCopy::exact` refuses a thread-value layout that leaves an element of the tile out or holds one twice, so a loop over each thread's partition through views needs no bounds guard.
