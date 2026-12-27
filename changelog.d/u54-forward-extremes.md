kind: feat: forward mode through the maximum and minimum reductions (U54)
---
Forward-mode autodiff now differentiates a maximum or minimum reduction. A tie takes the tangent of the first lane holding the extreme, as the oracle does. Other non-linear collectives still refuse by name.
