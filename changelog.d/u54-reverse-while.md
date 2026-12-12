kind: reverse mode of `While`
---
`unpopped_autodiff::reverse_bounded` and `reverse_module_bounded` differentiate kernels with `While` in reverse mode.
The caller states the most passes one entry of a `While` may make; the produced kernel traps before the next one.
`reverse` and `reverse_module` still refuse `While`. Checked against forward mode.
