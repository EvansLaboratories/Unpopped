kind: feat: lift a memory read or `i++` in the right operand of `&&`/`||`
---
The C-family kernel-body walker lowers a right operand that reads memory or updates a local under an `If` on the left operand, so it runs only when C runs it (it declined before). Checked on the oracle, including an out-of-bounds read that a skipped operand must not perform.
