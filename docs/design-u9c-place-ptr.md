# Design: `Place::Ptr` and pointer values (ROADMAP U9c)

*2026-12-04, unpopped-conformance lane.*
Builds on `docs/options-u9c-pointer-values.md` (level (b), `Place::Raw`/`AllocRaw`, built) and supersedes the
deferral D-R4-3 (`docs/u3-row4-scopes-and-memory-spaces.md` 3.1).

## 1. Authority and patent position

Board item 554, answered by CireSnave 2026-12-04, verbatim: **"554: B"**. As recorded there: pointer arrays and
`Place::Ptr` are unblocked in both forms (native address for CUDA, C and PTX; the (buffer id, offset) form for HLSL,
Slang and WGSL), accepting the patent risk on US8997066B2 claim 21. Conditions: this note cites the answer, quotes the
limb, says which lowerings define a tag variable, lists the re-read triggers and tells the emitter owners; patents-1
reads it before the first code push.

**Not covered, still held:** a generic memory space with an inference pass (US12578941B2), and host or other-device
pointers passed into a kernel and translated (US8862831B2).

The limb, as quoted by unpopped-patents-1 in `docs/PATENT-SWEEP.md` (branch `lane/patents-1-ptr-reread`, `63e332b6`;
the ellipses are that record's; not legal advice, and no patent text was re-read for this note):

> "generating lower level pointer emulation instructions ... representing each of the one or more pointers by at least
> defining a tag variable for storing a tag value to identify an array or a global memory resource and an offset
> variable for storing an offset value to identify a position within the array or global memory resource which are
> useable to either emulate assigning ... or to emulate dereferencing"

Claim 21 also recites inlining the lower level instructions into a single function.

| Lowering | Pointer representation | Defines a tag variable? |
|---|---|---|
| CUDA / C (incl. `unpopped-cpu-c`) / PTX | the machine address | **No**, as long as it never adds a base id |
| HLSL / Slang / WGSL | (buffer id, offset) | **Yes**: the accepted risk |
| Interpreter (`oracle`) | (base, offset), needed for bounds and race checks | **Treat as yes** (patents-1 named "a likely oracle `Value`") |
| IR itself and `unpopped-convert` | opaque pointer local; no base id is a field or an operand | No tag value is stated in the IR; **patents-1 to confirm** |

**The interpreter (PM ruling, 2026-12-04), verbatim:** "the interpreter's (base, offset) is the same shape as 554 B's
HLSL/Slang/WGSL form; the PM read B as covering it, 2026-12-04; CireSnave has not been asked separately".

## 2. Scope

A pointer value that is chosen at run time. It is made **inside the kernel** from a buffer parameter or an allocation,
kept in a local, offset, selected, and (slice 3) stored in a kernel array. It never crosses the launch boundary.

So a grouped GEMM whose host builds the array of `A`/`B`/`C` addresses is **not** delivered by this: that is the held
translated-host-pointer shape. The host keeps passing offsets into bound buffers (`kernel_gemm_ptr_array.rs`, #605),
and the kernel may turn an offset into a pointer.

## 3. IR shape

* **Declaration.** A pointer local: `LocalDecl` gains a pointer kind with a pointee `ElementKind` and a
  `MemorySpace`. The space is **written, never inferred**. (A space left to run time is written too: section 11.)
* **One new statement**, `Stmt::SetPtr { local, value: PtrExpr }` (`Stmt` is exhaustive: **BREAKING**, once). `PtrExpr`
  is `#[non_exhaustive]`:
  * `Base { base: PtrBase, index }`: element `index` of `PtrBase::Buffer(param)` or `PtrBase::Alloc(alloc)`;
  * `Offset { from: local, by }`: pointer plus an element count;
  * `Select { cond, then: local, els: local }`.
* **Access.** `Place::Ptr { local, offset }` (additive: `Place` is `#[non_exhaustive]`), taken by `Load`, `Store`,
  `MaskedLoad`, `MaskedStore` first; atomics and `CopyAsync` declined by name until a later slice.
* **`ScalarExpr` gains nothing.** A pointer cannot be compared, cast to an integer, printed or stored in a buffer, so
  no program can observe a representation. There is no null in this design.
* No `Param`, `ParamKind::Struct` or `ParamsBlock` change, and no thread-set, memory-kind or copy-count annotation on
  them (U23 guard). Pointers as parameters, call arguments, results or struct fields are out of scope.

## 4. Rules (checker and interpreter; a typed refusal or trap, never UB)

* Every `PtrExpr` source of one local agrees with its declared space and pointee element (no puns: `Raw` does those).
* Role: a `Store` through a local that **any** `SetPtr` can point at a `Read` buffer or `Constant` allocation is refused
  statically.
* Use before set traps. A dereference out of its base's bounds traps (an out-of-range intermediate offset does not).
* Races and initialization are checked on the base actually reached, as for `Logical` and `Alloc`.
* Effects and optimizer passes treat `Place::Ptr` as may-alias every base any `SetPtr` of that local can name.
* A pointer into an allocation dies with it; a `Private` pointer is never visible to another thread.

## 5. Emitters

Every emitter declines `SetPtr` and `Place::Ptr` by name until taught. `unpopped-cpu-c` lowers to a native `T*`; it
cannot bounds-check (the C ABI carries no storage length, as for `Raw`), so out-of-range stays the interpreter's to
find. An HLSL/Slang/WGSL emitter that emulates with (buffer id, offset) takes on the risk of section 1: **its owner
must read this note first** (fishstringer and Baracuda; this lane asks pm-kernels to carry the notice).

## 6. Re-read triggers

From patents-1's record: a change to this note's shapes; a pointer value in the interpreter or an emitter that carries
a base id at run time (slices 2 and 4 below); a generic space or space inference; a launch argument that is a host
pointer. Added here: any operation that lets a program observe a pointer's representation.

Added after the read (PM): **claims 1, 13 and 18** of US8997066B2 (arrays of local or shared variables) are a re-read
trigger if the interpreter grows such arrays (slice 3 and anything like it).

## 7. Slices

1. IR, serialization and `check_kernel` rules.
2. Interpreter, with asymmetric multi-base data and mutants that fail by value (wrong base, wrong offset, role, bounds).
3. Kernel arrays of pointers (`Private`/`Shared` only). Needs its own statement shapes: designed in an amendment here.
4. `unpopped-cpu-c` native lowering with `emit_agrees` differentials; typed declines elsewhere.
5. `unpopped-convert`: lift a run-time-chosen `T*`; the static-base walker path stays as it is.

## 8. patents-1's read (2026-12-04 at `4f215c54`, claim limbs as quoted, nothing re-fetched; findings, not a clearance)

* Slices 1 and 4 (opaque IR pointer, `SetPtr`, checker, native `unpopped-cpu-c`): outside as read (no tag variable; the
  limb is broad and a person should construe it).
* Slice 5 (choosing the space of a CUDA `T*` by following its sources) is US9058192B2 and the held inference shape:
  **held, no code.**
* Slice 3: unread until designed. The HLSL-form acceptance of 554 B is claim 21 only, not claims 1, 13 or 18.

## 9. As built in slice 1

* `LocalDecl::pointer(elem, space)`. The first `SetPtr` in a scope declares the local there; later ones reassign it.
* Refused by name: a pointer used as a value, in a group or as a result; Tensor, Tile or laid-out allocations; a
  sub-byte pointee; a pointer that may name both a read-only and a write-only base.
* A load through a pointer is treated as divergent by the barrier-uniformity check.

## 10. As built in slice 4

* `unpopped-cpu-c` (`src/pointer.rs`): a native `T*`, per thread in a launch; displacement is integer arithmetic, so an
  out-of-bounds intermediate offset is not C undefined behaviour. No base id, no bounds check on a dereference.

## 11. A pointer whose memory kind is decided at run time (ROADMAP U87, 2026-12-11)

* `MemorySpace::Generic`, on a pointer local only. It says "no one space is stated"; it is not a list of the spaces the
  pointer may name, and no allocation can have it.
* A `Generic` pointer takes any base and any source pointer of the same pointee. A pointer of one space never takes a
  `Generic` source (there is no narrowing and no test of which memory a pointer is in).
* Roles, effects and races are unchanged: they already follow every base a `SetPtr` of the local can name. No access
  is rewritten according to what that finds: a `Place::Ptr` through a `Generic` local stays one access.
* A GPU emitter declines a `Generic` pointer by name. Lowering one needs this note revisited first.
* `unpopped-cpu-c` needs nothing new: C has one address space, so the local is the same native `T*`.
* Not here: arrays of pointers in memory, pointer/integer conversion, pointers as parameters, and the source walker.


— lane: unpopped-conformance

## 12. A pointer array the host builds (ROADMAP U107, design 2026-12-12; union rows CUTLASS 12, Slang 6)

*Design only; no code until patents-1 has read this and pm-kernels has re-checked at the release (board 616 A).*

* **What it is.** A kernel parameter holding N pointers the host filled before launch, each naming one bound buffer of
  one element type (grouped GEMM: the `A`/`B`/`C` address of each problem). The kernel reads element `i` into a pointer
  local and uses it through `Place::Ptr`, as in sections 3 and 4.
* **IR (all additive; `ParamKind` and `PtrExpr` are `non_exhaustive`, no `Stmt` change).**
  * `ParamKind::PtrArray { elem, role, len }`: `role` is `Read` or `ReadWrite` and says what the **pointee** allows; the
    array itself is always read-only to the kernel. `len` is the element count when known.
  * `PtrExpr::FromArray { array: param, index: ScalarExpr }`: the pointer at `index`; its local is `Global`, pointee
    `elem` (a `Generic` local also takes it, section 11).
* **Rules.** `index` out of `len` traps. A `Store` through a local any `FromArray` of a `Read` array can reach is refused
  statically (section 4's role rule). Effects and races follow every buffer the launch can bind to that array, so an
  optimizer treats such a pointer as may-alias all of them. No null, no comparison, no cast to an integer, no store of
  a pointer into memory: the array is the only way a pointer crosses the launch boundary, and only inward.
* **Launch contract.** Each array element names one of the launch's bound buffers plus an element offset. The host
  cannot hand the kernel an address that is not one of its bound buffers, so a pointer never refers outside the launch's
  own storage. The interpreter checks that at bind time and bounds-checks each dereference against that buffer.
* **Emitters.** Interpreter and `unpopped-cpu-c` first (cpu-c: an array of `T*`, filled by the host harness). The CUDA
  emitter takes it as a `T* const*` parameter. Every other target declines by name until taught; no emulation.
* **Still held, not here:** pointers stored by the kernel, pointer arrays in kernel memory, pointer/integer conversion,
  a pointer passed as a call argument or result, pointers to host memory or another device.
* **Open question for patents-1:** does binding an array element to (buffer, offset) in the interpreter count as the
  section 1 tag shape? The ruling in section 1 already treats the oracle as "yes", so this adds no new exposure.
* **Dependency recorded (patents-1 read 2026-12-11, `.lane-state/patent-reasoning/u104-ptrarray-design-read-20261211.md`).**
  This section is outside as read **conditional on the status read at the release staying as it was** (secondary read
  only so far). The step that turns a host-named (buffer, offset) into a native `T*` belongs to the **launcher**
  (harness, Baracuda), not to the IR, the checker or any emitter: no compiler or emitter text may claim it. If the
  status changes, this section goes back to patents-1 before release.

## 13. Pointers built inside a kernel (ROADMAP U104, 2026-12-12; union rows CUDA 76, Mojo 6, Slang 6, Triton 8)

* **A pointer array** is a per-thread local: `LocalDecl::pointer_array(elem, space, len)`. It holds pointers only, and
  the element type states their space (`Generic` allowed, on the footing of section 11). It is in scope in the whole
  function, as an allocation is. `Stmt::StorePtr { array, index, from }` writes an element and
  `PtrExpr::Element { array, index }` reads one. No other statement takes an array.
* **Pointer to integer:** `Stmt::PtrToInt { local, from }` declares a `U64` local holding the address in bytes.
* **Integer to pointer:** `PtrExpr::FromInt { value }`, in the space the destination local declares. Adding a multiple
  of the element size moves by that many elements. The integer is meaningful only in the launch that made it. Both
  conversions are the entry function's only.
* **Rules.** An element never stored, an index out of the array, an integer that names no memory this thread can reach,
  and an address that splits an element all trap. The checker cannot know the base behind an integer, so the interpreter
  applies that base's role at the access. Effects take such a pointer as may-alias every memory of its pointee the space
  takes.
* **Interpreter.** An array element is the same (base, offset) a pointer local holds, stored apart from the other locals.
  An address is a region for the base and its owner (the buffer, the block's `Shared`, the thread's `Private`) plus a
  byte offset, so another block's or thread's memory is not named. The values are not those of any device.
* **`unpopped-cpu-c`** lowers to an array of native `T*` and to casts.
* **Every other emitter declines both by name.** No (buffer id, offset) lowering of either is built, and section 1's
  form does not extend to them.
* **C source** (`unpopped-convert`): `T* a[N];` (with an optional initialiser list), `a[i] = p;`, a pointer read back from
  `a[i]`, `(uintptr_t)p` and `(T*)x` of a 64-bit integer lift to the forms above. The array and every pointer made from an
  integer are `Generic`: C does not say the space, and nothing is inferred. It declines a pointer stored at another
  pointee type or at an offset not known to be whole elements, a 32-bit integer on either side, arrays of more than one
  dimension, and pointers to vectors, structs or sub-byte types.
* **Not here:** a pointer array in `Shared` memory, arrays the host builds (section 12), pointer comparison, a generic
  space with an inference pass.

— lane: unpopped
