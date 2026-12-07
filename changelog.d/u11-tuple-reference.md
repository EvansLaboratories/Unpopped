kind: an `ExternDecl` with a tuple result can have a `reference` (U11)
---
The checker accepts a reference that returns one value per declared result (`result`, then `results`), and the oracle (both
evaluators) and `unpopped-cpu-c` pass every result back. Before, a reference for two or more results was refused. Tests: check, run,
and a compiled-C differential, launched and unlaunched.
