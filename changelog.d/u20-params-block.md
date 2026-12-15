kind: Added
---
`launch_cases()` has a params-block case (`params_block_i32`): two scalars passed as one struct parameter. A runner of the corpus must bind `KernelArg::Struct`, or decline that case by name.
