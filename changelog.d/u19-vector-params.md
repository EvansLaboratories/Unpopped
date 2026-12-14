kind: CUDA vector kernel parameters passed by value (`unpopped-convert`)
---
The C-family walker lifts a by-value vector kernel parameter (`float2 v`, `cuFloatComplex alpha`, `int4 n`) as one struct
parameter with the fields `x`, `y`, `z`, `w`, copied into lanes the body may write; it declined before. Verified on the oracle.
