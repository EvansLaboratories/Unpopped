# Design note: a 32-bit atomic over 16-bit elements, as C source writes it (ROADMAP U115)

Status: **proposed; no code.** Waiting on a ruling from pm-kernels; nothing is built until then. Base: `72180b63`.

## The source shape

Baracuda's `atomic::add<__half>` and `add<__nv_bfloat16>` add one 16-bit element with a 32-bit compare-and-swap on the
word that holds it:

    uintptr_t addr_int = reinterpret_cast<uintptr_t>(addr);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr_int & ~uintptr_t(3));
    bool is_high = (addr_int & 2) != 0;
    unsigned int old = *aligned;
    unsigned int assumed;
    do { assumed = old;  /* add `val` to the 16-bit half `is_high` picks */
         old = atomicCAS(aligned, assumed, new_word);
    } while (assumed != old);

The scatter and gather-backward kernels call it. In a census of the Baracuda corpus at about the same commit, about 48
instantiations end here: the checker refuses the lifted kernel with "a pointer from an integer with no memory it could
name" (no `uint32_t` buffer is bound) or "a Ptr place here" (one is bound, for example an out-of-bounds counter, and an
atomic does not take a `Place::Ptr`).

## What already exists

* The walker carries a pointer to a buffer as a base and a byte offset, and lowers an atomic through a cast of it to
  `AtomicRmw`/`AtomicCas` on a `Place::Raw` (`unpopped-convert/src/kernel_body/pointer.rs`, `calls.rs`).
* `Place::Raw` takes `AtomicCas` with a `U32` element over a buffer of another element type, at a byte offset. A
  misaligned or out-of-range offset is a typed trap.

What is lost is the base: `(uintptr_t)p` lifts to `Stmt::PtrToInt`, and the cast back is a `PtrExpr::FromInt`, a
run-time pointer that names a buffer of its own element type only.

## Options

**A. Keep the base through the integer (walker only).** For a pointer whose base is a buffer, `(uintptr_t)p`,
`x & ~3` and `(x & 2) != 0` stay symbolic: the cast back is the same buffer at byte offset `off & !3`, and the test is
`off & 2`. No IR change; every emitter that lowers a raw atomic lowers these kernels.

* This is sound only if the buffer's first byte is 4-byte aligned. A 16-bit buffer need not be (a slice that starts at an
  odd element), and then the source rounds to a different word than the lifted kernel would. No parameter can state an
  alignment today. So the walker would take it from the caller (`LiftContext`, as struct layouts are taken), and decline
  without it. The claim is the caller's and the launcher must keep it; the IR does not check it.
* Any other arithmetic on the integer, a mask other than these, an integer that escapes (stored, compared, passed out of
  an inlined call) or a pointer base declines.

**B. Atomics through a run-time pointer.** Let `FromInt` name a buffer of another element type, and let `AtomicRmw` and
`AtomicCas` take a `Place::Ptr`. Faithful with no alignment claim (an address that splits an element already traps), but
it widens the checker and the interpreter, and only `unpopped-cpu-c` lowers `FromInt`, so no GPU emitter would take
these kernels.

**C. Keep declining.**

## One thing either option leaves

The helper's first read, `*aligned`, is a plain load of a word that other threads compare-and-swap. The source is a data
race by the letter (the loop corrects it), and the interpreter reports an atomic and a plain access to one element as a
race when two threads hit the same word. Lifting keeps the plain load: the walker does not promote it to an atomic read.
So the interpreter will report a race for kernels with duplicate or neighbouring indices, and a differential test of
these kernels can only use indices that fall in distinct words.

## Recommendation

A, with the alignment taken from the caller and the decline otherwise unchanged.

— lane: unpopped
