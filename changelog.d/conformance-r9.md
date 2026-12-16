kind: test: a float literal in an integer kernel, admitted by the checker and declined by the oracle (red until closed)
---
Tests only. A bare float constant used as a buffer coordinate or a stored value in a kernel whose compute type is an integer passes the checker, and the oracle then declines it as an integer expression outside its subset. The tests state the agreement the two should have and are red until the checker refuses the form by name or the oracle reads an integer-valued literal; the control with an integer literal passes.
