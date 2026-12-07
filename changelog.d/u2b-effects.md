kind: kernel effects analysis (U2b)
---
`unpopped::effects::{effects, module_effects}` return `KernelEffects`: storage read, written and accessed atomically, barrier and
collective scopes, other ordering, calls, launches and externs. `module_effects` also follows calls and launches, mapping callee
buffers through the arguments. A may-analysis: every branch counts and indices are not looked at. Additive. Not
`kernel::Effects`, which is what an extern declares. Tests: `crates/unpopped/tests/kernel_effects.rs`.
