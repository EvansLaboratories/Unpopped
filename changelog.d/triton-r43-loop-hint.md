kind: `ScheduleHint::Loop` carries per-loop compiler attributes
---
`ScheduleHint::Loop { stages, flatten, disallow_acc_multi_buffer, disable_licm }` states attributes of the innermost
enclosing loop. It changes no result: the oracle and `unpopped-cpu-c` ignore it. `check_kernel` refuses it outside a loop
or with 0 stages. Covers part of Triton union row 43 (`warp_specialize` is not carried). Additive: `ScheduleHint` is
`non_exhaustive`.
