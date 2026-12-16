# Design note: the rest of the pointer group (union rows CUDA 76, Slang 6, Triton 8, Mojo 6)

Status: pieces 1, 2a, 3a, 4a and 5a are built (stated spaces only, 0.143); an entry-function pointer and a struct pointer field bound at launch is built too (0.143.5). The generic (space-less) forms 2b-5b are not built and stay held. Builds on `design-u9c-place-ptr.md` sections 3, 11, 12 and 13.

## What holds today

Pointer locals (`Place::Ptr`, `SetPtr`), a run-time (`Generic`) space, per-thread pointer arrays, a host-built pointer
array parameter, and both pointer/integer conversions. A pointer cannot cross a `Call`, sit in a struct, live in
`Shared` memory, or be compared.

## Proposed pieces, in this order

1. **Comparison (built: `Stmt::PtrCompare`, `PtrCompareOp`, `tests/kernel_ptr_compare.rs`).** The result is a `Bool` local; it reports no address space and no pass uses it to change a pointer. `unpopped-cpu-c` declines it by name (it spells no `Bool` local). `PtrExpr` stays as it is; a new statement declares a `Bool` local from two pointer locals
   (`==`, `<`). Defined when both point into the same memory; `==` of two different memories is false; an order
   between two different memories traps in the interpreter. Small, no aliasing effect.
2. **Call parameters and results (parameters with a stated space built: `ParamKind::Pointer`, `CallArg::Ptr`, `tests/kernel_ptr_call.rs`; the join is a check at each call site and rewrites nothing; results and a `Generic` parameter are not built).** `CallArg::Ptr(local)` and a pointer parameter whose declared space and pointee
   the argument must match (`Generic` takes any). The checker joins the bases a parameter can name over every call
   site, so roles, effects and races stay what they are inside one function. A recursive call joins to a fixed point.
   A pointer result is the same join on the return. This is the largest piece and the one the three front ends need.
3. **A pointer in a struct.** Falls out of 2 for a struct passed by value: a field is a pointer local of a group. *(Built for a stated `Global` or `Constant` space: `StructField::pointer`, filled by a `CallArg::Group` whose pointer members are checked as a pointer parameter is; `tests/kernel_ptr_struct.rs`. A struct in a launch has none, and `Generic` is not built.)*
   A struct with a pointer field stored in a buffer is not proposed.
4. **A pointer array in `Shared` memory.** *(Built for a stated space that is neither `Generic` nor `Private`: `KernelFn::shared_pointer_arrays` lists the entry function's pointer-array locals kept one per block; `tests/kernel_ptr_shared_array.rs`. No other access names it, so none reinterprets it.)* An allocation whose element is a pointer of a stated space. Reads and
   writes of an element are ordinary accesses for the race detector; the bases an element may hold are the join of
   every store to the array. The interpreter stores (base, offset) beside the allocation, never bytes, so no
   reinterpreting access to that allocation is admitted.
5. **A cluster-shared space for a pointer (Mojo 6).** A space only, after 2 and 4. *(Built for a stated pointer space: `MemorySpace::ClusterShared`, made only by `PtrExpr::Peer` from a `Shared` pointer and a block rank; the checker keeps the allocation, the interpreter keeps the rank, no integer address exists, no allocation is declared in it, and a `Generic` pointer never takes it; `tests/kernel_ptr_cluster_space.rs`.)*

## Rules that do not move

No pass changes a base address. No (buffer id, offset) lowering is invented for a target without native pointers:
such an emitter declines by name. An access through a pointer stays one access.

## Not proposed

Function pointers, pointers to host or another device's memory, a generic space with an inference pass, and alias
analysis beyond the join above (`restrict_params` is what a producer states).
