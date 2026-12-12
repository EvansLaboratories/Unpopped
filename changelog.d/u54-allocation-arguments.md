kind: additive: reverse mode through allocations passed to a call (U54)
---
`unpopped_autodiff::reverse_module` now takes calls that pass an allocation to a buffer parameter, as forward mode does.
Checked against central differences through the oracle, with an array of the entry and one of a callee.
