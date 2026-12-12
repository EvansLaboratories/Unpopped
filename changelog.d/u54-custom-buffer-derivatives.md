kind: custom derivatives of functions with buffer parameters
---
`unpopped_autodiff::CustomDerivative` now accepts a function with buffer parameters. Its derivatives take the buffers as
they are, then a tangent buffer (forward) or a read-write adjoint buffer (reverse) for each floating-point one. Forward
mode refuses a float buffer that is not differentiated. Reverse mode passes only the entry's `Read` and `Write` buffers,
so the derivative reads the values the call saw, and accepts atomic updates in the derivative. Checked against the
generated derivatives.
