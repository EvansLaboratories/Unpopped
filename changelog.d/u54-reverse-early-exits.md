kind: reverse mode of early exits and of `Shared` and `Global` allocations
---
`unpopped-autodiff` reverse mode covers `Break`, `Continue`, `Return`, in the entry and in called functions, and `Trap`,
by rewriting the exits as integer flags before the two sweeps. It also covers float `Shared` and `Global` allocations,
each with an adjoint allocation in the same memory. Barriers and atomics are still refused. Checked against forward mode.
A `Bool` local declared in a branch or a loop is now refused by name, where reverse mode reported an invalid kernel.
