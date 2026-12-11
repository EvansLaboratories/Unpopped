kind: **BREAKING**: `Stmt::RegisterBudget`, a register budget per warpgroup inside one block
---
`Stmt::RegisterBudget { regs_per_thread }` says how many registers each thread of each warpgroup may use from that point
(PTX `setmaxnreg`). The registers move between the warpgroups of one block only. Every thread executes it together, in a
launch of whole warpgroups, with one count per warpgroup, each a multiple of 8 from 24 to 256; the new error is
`KernelError::RegisterBudgetUnsupported`. It changes no value, so the oracle and `unpopped-cpu-c` ignore it. Verified by
an exchange between two warpgroups against a hand reference (with a wrong-partner mutant), the checker's refusals, and the
C being identical with and without the statement.
