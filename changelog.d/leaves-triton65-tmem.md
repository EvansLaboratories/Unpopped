kind: a tensor-memory cell as a memory operand of `Stmt::ExternCall`
---
A `Place::Alloc` of a `MemorySpace::Tensor` allocation can now be a memory operand of an extern call (ROADMAP U105,
union row Triton 65): the cell is `lane * columns + column`, the kernel must be launched, the allocation must have the
shape the `tcgen05` statements take, and the declaration must list `Tensor` in the effect it uses. Ordinary loads and
stores still refuse tensor memory. The interpreter and `unpopped-cpu-c` refuse the call by name, as they refuse every
call with memory operands, so only a target body runs it.
