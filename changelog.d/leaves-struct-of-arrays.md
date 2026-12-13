kind: `AllocDecl::struct_of_arrays`, a named struct of arrays (CuTe 19)
---
- `AllocDecl::struct_of_arrays(name, members)` names each member `name.member`; each keeps its own element type, length and alignment. The members are ordinary allocations.
