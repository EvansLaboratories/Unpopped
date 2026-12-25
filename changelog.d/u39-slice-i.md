kind: Changed
---
Smaller C-family walker functions (U39 slice I): `stmt` hands its loop and `return` arms to `loop_statement` and `return_statement`. A pure move; the lifted IR is unchanged.
