kind: reverse mode of callee allocations with initial values
---
`unpopped_autodiff::reverse_module` and `reverse_module_with` accept a callee's `Private` allocation with initial values:
the inlined copy has them stored into it at the start of every call, so a call in a loop starts from the table again. A
callee allocation sized by a parameter is still refused. Checked against central differences.
