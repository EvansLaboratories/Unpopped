# Warp roles

Status: built (local). ROADMAP: U122; union rows CUDA 79, CuTe 58, CUTLASS 60, Triton 58.

A **warp role** is a region only some subgroups of one block run: `if` of `ExecId::WarpRole { first, warps }` with no `else`. The leaf is `1` for a thread whose subgroup index lies in `first..first + warps`. A producer role and a consumer role are two such `if`s in one kernel.

Rules the checker enforces (`KernelError::WarpRoleUnsupported`):

- the launch names one subgroup size, and `first + warps` is at most the block's subgroup count; `warps` is at least 1;
- the leaf is the whole condition of an `if` with no `else`;
- two roles of a kernel do not overlap, and a role does not nest in another;
- a role's body holds no block-wide barrier. A named barrier (`BarrierKind::Named`, `NamedArrive`) is allowed: it is how roles meet.

Roles are inside one block only. They are independent: they share nothing but a barrier, and no statement of the IR makes one role wait for another's state other than through such a barrier.

**NVIDIA only.** Only an NVIDIA emitter lowers a role. The reference interpreter refuses the leaf by name (`KernelTrap::Unsupported`), and `unpopped-cpu-c` refuses the execution id by name. Another target keeps writing the same split as an `if` on `SubgroupId`.

`Stmt::RegisterBudget` (a warpgroup's registers per thread) and the pipeline role as schedule data (U106) are unchanged and compose with it.

Breaking: `ExecId` gains a variant and `KernelError` gains `WarpRoleUnsupported`; both are `non_exhaustive`, so only callers that match without a wildcard notice.
