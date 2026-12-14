kind: convert: conversion intrinsics to half and bfloat16 (U19)
---
`__double2half`, `__double2bfloat16` and `__{int,uint,ll,ull}2{half,bfloat16}_{rn,rz,rd,ru}` lift to one cast that rounds once from the source value. Tested with inputs where rounding through `float` first gives a different result.
