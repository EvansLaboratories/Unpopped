kind: docs: notes consolidated; affected versions of the 0.81.3 constant fixes
---
Per-item notes now live in `docs/PATENT-SWEEP.md` and the crate documentation. Comments and documents only.

Affected versions of what 0.81.3 fixed, wrong values returned: unsigned constant operations in float kernels in the oracle, 0.78.3 to 0.81.2; array sizes from constant locals in the converter, 0.56.12 to 0.81.2; some signed literals and enumerator initialisers in the converter, in versions from 0.56.12 to 0.81.2 (it varies by expression).
