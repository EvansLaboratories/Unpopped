kind: refactor
---
Smaller C emitter functions (U39 slice L): `function_text` hands its binary-operator and local spellings to `kernel_binary` and `local_spelling`, and `collective` hands its type and scope checks to `collective_spec`. No behaviour change.
