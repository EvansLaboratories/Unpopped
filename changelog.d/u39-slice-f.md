kind: refactor: smaller C-family walker functions (U39 slice F)
---
`unpopped-convert`: `bind_param` becomes one method per parameter shape (buffer, vector buffer, scalar, texture, surface), the match on `PShape` kept exhaustive. `declaration` (71 code lines) hands the struct, `auto` and deduced or plain typed forms to three methods and is 38. No behaviour change: the 987 `unpopped-convert` tests pass and clippy is clean.
