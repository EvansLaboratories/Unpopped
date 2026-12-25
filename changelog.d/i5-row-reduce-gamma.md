kind: Added
---
A row reduction with a per-column weight (RMS norm's gamma, `input(1)` broadcast over rows) is pinned: the op oracle and the lifted kernel agree within the documented tolerance, and reading every input from the first buffer turns the test red. ROADMAP I5 now names the three gaps still open (block-dequant read-through `View`, mixed-dtype `Contraction`, `Access::Attention`) and no longer says it waits on the groupshared ruling, which X4 recorded as answered; the stale "Groupshared / cooperative scope call" decision row is removed.
