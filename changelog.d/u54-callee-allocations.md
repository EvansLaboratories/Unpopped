kind: additive: reverse mode of callees with `Private` allocations (U54)
---
`unpopped_autodiff::reverse_module` now takes callees that read and write `Private` allocations of a fixed size without
initial values; each inlined call gets its own copy. Other callee allocations are still refused by name. Checked against
central differences through the oracle, for a call in a loop and with a custom reverse derivative.
