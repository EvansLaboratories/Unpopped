kind: fix: a counted loop whose bound can be above its counter's range is lifted as a general loop
---
`for (int i = 0; i < n; ++i)` with an unsigned or wider `n`, and `for (unsigned i = 0; i < n; ++i)` with a 64-bit `n`, now compare in the common type as C does; a bound of the counter's own range, and a constant that fits, keep the counted form.
