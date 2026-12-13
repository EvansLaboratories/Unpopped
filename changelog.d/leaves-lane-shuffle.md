kind: Breaking: `Stmt::LaneShuffle`, a one-thread vector lane shuffle or rotate (Mojo 53)
---
- New `Stmt::LaneShuffle { values, lanes, results }`: `results[i]` receives `values[lanes[i]]`, so shuffle, interleave and rotate are constant index lists. The interpreter runs it; cpu_c declines it by name. Exhaustive matches on `Stmt` need the arm.
