kind: additive: reverse mode of a kernel with `Private` allocations (U54)
---
`unpopped_autodiff::reverse` and `reverse_module` now take a kernel that reads and writes `Private` allocations and reads
`Constant` ones. Each float `Private` allocation of a fixed size and no layout gets an adjoint allocation that starts as
zeros; a load adds into it, and a store takes the element's value and clears it. Float `Shared` and `Global` allocations,
and callees with allocations, are still refused by name. Checked against forward mode as its transpose, through the
oracle.
