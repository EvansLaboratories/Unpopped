kind: test: conformance round 6 (block-SPMD tile program mutants)
---
Tests only. A mutation pass over the block-SPMD tile program lowering and its array interpreter (39 mutants: 38 killed, 1 equivalent) found one gap, an unsigned subtraction in the offsets, now pinned by a reversed-copy test run both ways. No source change.
