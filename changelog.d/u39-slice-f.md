kind: refactor: smaller C-family walker functions (U39 slice F)
---
`unpopped-convert`: `bind_param` becomes one method per parameter shape (buffer, vector buffer, scalar, texture, surface), the match on `PShape` kept exhaustive. No behaviour change: the 981 `unpopped-convert` tests pass and clippy is clean.
