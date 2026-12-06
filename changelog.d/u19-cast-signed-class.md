kind: fix: lift `(T)-x` with `T` a type alias; `isfinite`/`isinf` of an operand that is not the compute type (U19)
---
The C-family kernel-body walker reads `(Acc)-1` / `(Acc)+x` as the cast of the signed operand when `Acc` is a type and no variable has the name (the grammar hands it over as a subtraction; it declined by name). `isfinite` and `isinf` compare with a constant of the operand's type, so `isfinite((double)x)` in a `float` kernel lifts (it was a type mismatch). Census at this change (`docs/u19-census-tool/README.md`): 1842 of 2043 real instantiations lift (was 1838).
