kind: feat: reverse mode through the sum reduction and the sum scans (U54)
---
Reverse-mode autodiff now differentiates a top-level sum reduction and an inclusive or exclusive sum scan: the adjoint of a reduction is the reduction of the adjoints, and of a scan the total minus the shifted prefix. Every other collective, a collective in control flow and a kernel with a float Shared or Global allocation refuse by name.
