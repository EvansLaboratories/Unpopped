kind: Added
---
`docs/return-before-barrier.md` states per target what a `Return` before a `Block` barrier means (the checker admits it, the oracle traps `BarrierMismatch`, the serial C declines by name, and the CUDA and SPIR-V/GLSL choices belong to their emitter lanes). One new test runs a single divergent-`Return` kernel through the checker, the oracle and the serial C. No checker change.
