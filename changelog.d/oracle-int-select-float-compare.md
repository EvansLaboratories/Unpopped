kind: the oracle runs an integer choice on a float comparison
---
`int a = v < 2.5f ? n : 0;` stopped in the reference evaluator with `Unsupported("comparison of a non-integer operand")`: a
comparison inside an integer expression read both operands as integers. Float operands now compare as floats. Found while
testing the general `for`; regression test in `kernel_body_general_for`.
