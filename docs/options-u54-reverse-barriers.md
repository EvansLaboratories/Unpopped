# U54: reverse mode through barriers (design note, no code)

Status: options for a ruling. `reverse` refuses `Stmt::Barrier` today (`crates/unpopped-autodiff/README.md`, the paragraph on
reverse mode; `reverse.rs` doc comment). Forward mode treats a barrier as carrying no value (`lib.rs`, `carries_no_value`), so
forward mode already runs through one. This note is about the reverse sweep only.

## Why a barrier is hard in reverse

Reverse mode runs each thread's statements backwards. Today that is sound because, with barriers and atomics refused, one
thread uses each element of a `Shared` or `Global` allocation, so a thread's adjoint of an element needs no ordering with any
other thread. A barrier is exactly what lets thread A read what thread B stored. Three things then stop being per-thread:

1. **Adjoint accumulation.** If A reads `s[j]` that B stored, the gradient flows from A back to B's store. Several readers of
   one element add into one adjoint element, and the adds race: they need an atomic add (as the global input adjoints already
   use) or a reduction.
2. **Order.** The reverse sweep must put the barriers back in reverse order, and each thread must not run the adjoint of a
   phase before every thread has finished the adjoint of the phase after it. A reversed barrier is still a barrier, but it
   sits between the reversed phases, so a barrier under thread-divergent control flow (already ill-formed) stays ill-formed.
3. **Forward values.** The adjoint of a phase needs that phase's forward values. A value another thread overwrote after the
   barrier is gone, so the forward sweep must keep what each phase read (a tape), per thread, in `Private` or `Shared`.

## Options

- **A. Per-phase tape plus atomic adjoints.** Split the kernel at barriers into phases. Forward: run all phases and tape every
  value a later adjoint needs. Backward: run the phases in reverse, a barrier between each, with atomic adds into every
  `Shared`/`Global` adjoint element. Cost: tape size is the forward values of every phase; the atomics make the gradient order
  unspecified (the same wording the buffer gradients already carry). General. Largest build.
- **B. Barrier-uniform subset.** Admit a barrier only where every `Shared`/`Global` element is stored in one phase and read in the
  next with no overwrite (the classic tile load, barrier, compute). Then no tape of overwritten values is needed, and only the
  adjoint adds need atomics. Anything else refuses by name. Smaller, covers tiled matmul and reductions.
- **C. Keep refusing.** State the reason in the error, leave the row to a named consumer.

## Recommendation

B, with a checker for the subset (the refusal names which element breaks it) and an oracle differential: the reverse kernel's
gradient against a finite difference of the forward kernel on a launch with more than one thread, on a tiled sum and a tiled
dot product, with a mutant that drops the reversed barrier and one that makes the adjoint add non-atomic, each required to turn
the differential red. A needs a ruling on tape size first.

## Ask

pm-kernels: B, A or C? No code until ruled; this row is the lowest priority.

— lane: unpopped
