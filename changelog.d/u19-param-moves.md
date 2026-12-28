kind: a kernel may move its pointer parameters (U19)
---
`unpopped-convert`: `A += n`, `A -= n` or `A++` on a buffer or vector pointer parameter declined as an assignment to something
that is not a scalar local. A pointer parameter the body moves now has an offset local starting at 0, as a moved pointer local
does; an unmoved parameter lifts as before. Two oracle tests in `tests/kernel_body_param_assign.rs`, scalar and vector pointer
(each failed before the change).
