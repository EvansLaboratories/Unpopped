kind: internal: a long checker function split in two, no behaviour change
---
The operand-layout rules for `Stmt::MmaRawDescriptor` moved out of `check_raw_descriptor` into their own function.
The refusals and their messages are unchanged; the `kernel_mma_raw_descriptor` tests pass as before.
