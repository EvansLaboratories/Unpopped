kind: **fix**: unrolled loops keep an integer cast's width; the walker lifts `~x`
---
A constant that passes through an integer cast now has the cast's width when the walker evaluates it, as at run time. The unary
`~` on integers lifts, in C's promoted type (it was a typed decline). Checked by oracle runs in `kernel_body_complement`.
