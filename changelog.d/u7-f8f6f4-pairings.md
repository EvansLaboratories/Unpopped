kind: additive: every `kind::f8f6f4` pairing and the `f16` accumulator for the fp8 atoms (ROADMAP U7 theme 3)
---
`MmaAtom::nvidia_m16n8k32_f8f6f4(a, b, acc)` takes any of e4m3, e5m2, e3m2, e2m3, e2m1 for A and for B with an `F16` or
`F32` accumulator; `MmaAtom::nvidia_m16n8k16_fp8(a, b, acc)` does the same for e4m3/e5m2 (PTX ISA 9.5 section
9.7.16.5.14). The placements are the ones already shipped (sections 9.7.16.5.9 and .10). Mixed `.dtype`/`.ctype` is not
expressible (one accumulator type per atom). US12314717B2: applies 519 B; wrapper read 2026-11-27; not a clearance; no
attorney; findings not advice. Tests: `tests/mma_atoms_f8_pairs.rs`.
