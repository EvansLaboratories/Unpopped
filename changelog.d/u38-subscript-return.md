kind: fix
---
The CUDA kernel-body lift declines an index through an `operator[]` whose return type is not the element's (it would
convert the value), and names the operator when its single return is not an element.
