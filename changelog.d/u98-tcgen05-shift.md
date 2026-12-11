kind: feat: Stmt::Tcgen05Shift, tcgen05.shift (U98)
---
* `Stmt::Tcgen05Shift { d, lane, col, two_block }`: move the rows of an 8-column strip of tensor memory down by one, for the
  32 lanes from `lane`. The interpreter runs the one-block form and leaves row `lane` uninitialised, since PTX does not say
  what it holds; the two-block form is refused by name, and `unpopped-cpu-c` declines both.
