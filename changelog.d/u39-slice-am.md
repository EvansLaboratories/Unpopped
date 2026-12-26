kind: refactor: smaller oracle row-reduce evaluator (U39 slice AM)
---
The oracle row-reduce evaluator is split into a run struct (the input read, one stage fold, the epilogue) and a per-step fold function. Behaviour is unchanged. ROADMAP U21 and CLAUDE.md now state the standing rule for the tiled surface address: the oracle keeps refusing `Stmt::SurfaceStore`.
