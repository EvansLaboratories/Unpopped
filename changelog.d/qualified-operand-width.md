kind: fix: the reference oracle rounds a qualified operation at its operand type
---
In a `double` kernel, a `Qualified` operation over `float` operands was evaluated at the compute dtype and then converted, so a stated rounding mode could be lost (an upward `float` add could return the value rounded to nearest). The oracle now evaluates it at the operand type. Results computed by the oracle for such kernels, including reference values compared against emitted code, should be recomputed.
