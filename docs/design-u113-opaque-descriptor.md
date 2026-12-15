# U113: an opaque descriptor passed between two calls (AMD buffer resources)

Status: design note. No code change proposed. Source: Baracuda `docs/unpopped-ask-hip-named-ops.md` item 4.

## The ask

`make_buffer_rsrc` (base pointer, stride, record count, flags) returns a 128-bit descriptor that buffer loads and
stores take. `ExternDecl` parameters and results are `ElementKind`s, so one extern cannot hand it to the next.

## What already works

The descriptor is a function of its four inputs and touches no memory. So each access can rebuild it: one `ExternDecl`
per access, with

- `mem`: one place operand for the base (`Read`, `Write` or `ReadWrite`), so the checker still sees the access;
- `params`: stride, record count, flags and the offset;
- a `BodyText::Symbol` body naming a C++ helper the HIP emitter ships, which makes the descriptor and does the access.

The builtin has no side effect, so a compiler can merge the repeated construction. That is expected, not measured here
(no ROCm on the development machine). The oracle declines a declaration with memory operands (it has no `reference`),
as for every such extern today.

## What it does not cover

A descriptor that is itself data: stored in a buffer, chosen at run time from a table, or built by code the kernel does
not have (bindless). That needs a value the IR can hold.

## If a consumer needs that

A named opaque type, not an `ElementKind` (the vocabulary and the oracle's value model stay as they are):

- `ExternType { name, bits }`, declared in the `Module`;
- an `ExternDecl` may name it as a parameter or result type, and a local may be declared with it;
- only an `ExternCall` produces or consumes such a local; loads, stores, arithmetic, casts and phis of it are refused
  by `check_kernel`;
- the interpreter and `unpopped-cpu-c` decline it by name.

This changes `ExternDecl`'s field types and `LocalDecl`, so it is a breaking release, and every emitter must decline it
by name until it lowers it.

## Decision

Keep the IR as it is. Baracuda's HIP stage uses the per-access form above. Revisit when a kernel needs a stored or
selected descriptor.
