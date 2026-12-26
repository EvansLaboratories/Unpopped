kind: refactor
---
Smaller scatter validation (U39 slice AG): `assert_valid_scatter` hands its composition and body assertions to `assert_scatter_composition` and `assert_scatter_body`. No behaviour change; the assertion messages are unchanged.
