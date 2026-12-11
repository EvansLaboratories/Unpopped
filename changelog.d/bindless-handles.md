kind: **BREAKING**: `Stmt::BindlessLoad` and `Stmt::BindlessStore`, buffer access through a runtime handle (Slang row 9)
---
A handle is a `U32` index into a table of buffer parameters that the statement names: it holds no address, and a kernel
may keep it in a buffer or compute it. The table's entries share one element type and one stated rank. Unless the
statement sets `nonuniform`, the lanes of a subgroup must pass the same handle, and `check_kernel` refuses one it cannot
show to be so. The interpreter traps a handle past the table (`KernelTrap::BindlessHandle`); `unpopped-cpu-c` refuses
both statements by name. Both enum additions are breaking for an exhaustive match. Textures through a handle are not part
of this.
