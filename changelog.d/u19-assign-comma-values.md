kind: assignment and the comma operator lift as values
---
`unpopped-convert`: assignment to a named scalar as a value (`while ((x = a[i++]) != 0)`) and the comma operator (`i++, j--`, also as a `for` update) lift. Verified on the launch oracle (`tests/kernel_body_assign_comma_values.rs`).
