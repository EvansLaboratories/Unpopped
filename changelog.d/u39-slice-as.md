kind: refactor: smaller output-shape derivation (U39 slice AS)
---
The output-shape derivation takes one small function per access kind (gather, reduction, contraction, window, im2col). Behaviour is unchanged.
