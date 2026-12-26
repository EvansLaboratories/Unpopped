kind: refactor: smaller oracle reduction evaluator (U39 slice AO); U112 re-review triggers
---
The oracle reduction evaluator is split into the axis split, the integer scope check, and a run struct (the per-position fold, the coordinates, the epilogue, the output offset). Behaviour is unchanged. ROADMAP U112 and CLAUDE.md now state the lane counts each permute row needs and three cases that need a fresh review before they are built.
