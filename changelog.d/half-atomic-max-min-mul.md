kind: feat: the half and bf16 atomic max, min and multiply helpers of the Baracuda kernels lift (U19)
---
`max`, `min` and `mul` on `__half` and `__nv_bfloat16`, the compare-and-swap helpers beside the add helper, lift as a loop on the element's own 16 bits: read it, combine in `f32` as the helper does (`fmaxf`, `fminf`, the product), round once to the element type, stop if nothing changes, else compare-and-swap. A NaN operand is dropped by `max` and `min` as `fmaxf` and `fminf` drop it, unlike the IR's float atomic `Max` and `Min`, which keep it. Only the helper's own bodies are recognised.
