kind: an exact `double` literal lifts in a `float` kernel (ROADMAP U19)
---
`0.0`, `0.5`, `1.0` and every other value exact as an `f32` lift as that `f32` widened, so `(x + 1.0) - y` stays `double` arithmetic as in C; an inexact one (`0.1`) still declines. Verified on the oracle with per-operation rounding against a `float`-literal control.
