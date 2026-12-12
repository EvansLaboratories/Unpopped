kind: a pure extern call used as a value in a loop condition or a `for` bound (U11)
---
`ScalarExpr::ExternPure` is now accepted in a `While` condition and in the `start`, `end` and `step` of a `For`; the
checker refused it there before. A `For` bound is evaluated once, so its call is made just before the loop. A `While`
condition is evaluated on every pass, so its calls move to the top of the body, followed by
`if cond {} else { break; }`, and the loop's condition becomes true; a `continue` comes back to them. A barrier in such
a loop is still refused when the condition may differ between threads. `effects` lists the declarations these calls
name. An index or a mask still cannot hold one. Checked against the oracle and by a compiled `unpopped-cpu-c`
differential.
