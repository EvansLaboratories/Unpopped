# L2 cache policy values (ROADMAP U101 residue): a design note

Status: **built** (pm-kernels ruled on the four questions below, 2026-12-27). Source: PTX ISA 9.5 9.7.10.21
`createpolicy` (public PDF, text read outside every repo).

**As built** (it differs from the proposal's sketch in one respect): the four forms are two types, so that a range cannot be
written where it was ruled out. `L2Hint` (`Copy`: `Priority`, `Fraction`) is what `AccessMark::L2` and `Stmt::AtomicRmwL2`
take; `L2Policy` (`Hint(L2Hint)`, `Range`) is what the tensor-map copies take. The fraction is `L2Fraction`, validated by its
constructor and by deserialization, so the checker has no fraction rule. `createpolicy.range.fabric` and `.cvt` are not
modelled. No pass chooses a value: every one is written by the caller.

The rest of this note is the proposal as it was ruled on; "today" means before the change.

## Where a policy is used today

`L2Eviction` (`Normal`, `Unchanged`, `First`, `Last`; `Copy`) names one priority. It sits in four places:

- `Stmt::CopyTensor`, `Stmt::PrefetchTensor`, `Stmt::CopyTensorStore`, each as `l2: Option<L2Eviction>`;
- `Stmt::AtomicRmw` as `l2: L2Eviction`;
- `AccessMark::L2(L2Eviction)` on a load or store (`AccessMark` is `Copy`).

An emitter builds the policy with `createpolicy.fractional` at fraction 1.0 and passes it as the `cache_policy` operand.

## What `createpolicy` offers beyond that (PTX ISA 9.5)

1. **Fraction-based**: `createpolicy.fractional.<primary>{.<secondary>}.b64 policy{, fraction}`: a fraction in (0.0, 1.0]
   of accesses get the primary priority and the rest the secondary; the secondary is `evict_first` or `evict_unchanged`
   (default `evict_unchanged`); the fraction defaults to 1.0.
2. **Range-based**: `createpolicy.range{.global}.<primary>{.<secondary>}.b64 policy, [a], primary-size, total-size`: three
   address ranges get the primary or the secondary priority: `[a, a + primary-size)`, the trailing `[a + primary-size,
   a + total-size)`, and the preceding `[a - (total-size - primary-size), a)`. `primary-size <= total-size`, the total at
   most 4 GB; outside the ranges the priority is unspecified. (`.range.fabric` names a fabric handle, `sm_100`; not in this
   note.)
3. **Converted** (`createpolicy.cvt.L2`): from an opaque CUDA access property. Not in this note: an opaque value with no
   meaning the IR can state.

All three are performance hints: no value depends on them, and the interpreter and serial C ignore them.

## Proposal

A policy **value** replacing the bare priority, in the four statements and in the access mark:

```
enum L2Policy {
    Priority(L2Eviction),                                  // today's meaning (fraction 1.0, default secondary)
    Fraction { primary: L2Eviction, secondary: L2Secondary, fraction: Fraction },
    Range { base: Place, primary: L2Eviction, secondary: L2Secondary, primary_bytes: u32, total_bytes: u32 },
}
enum L2Secondary { Unchanged, First }                       // the two PTX allows
```

- **The fraction is stored as the bits of an `f32`** (`u32`), validated at construction to be finite and in (0.0, 1.0]. Bits
  are exact, `Eq` and `Hash`, and need no scale to choose; the alternative, a rational `n / 65536`, restricts what PTX
  accepts and needs a rounding rule. `Fraction::new(f32) -> Option<Fraction>` is the only constructor.
- `Priority(p)` keeps today's meaning, so a migration is mechanical: `Some(L2Eviction::X)` becomes
  `Some(L2Policy::Priority(L2Eviction::X))`. This is **Breaking** (the field type changes on three statements and the
  atomic), so it is one PR with its own changelog fragment and the second-number bump.
- **`AccessMark` stays `Copy`**, so it takes only the `Copy` forms (`Priority`, `Fraction`); a `Range` holds a `Place` and
  is not `Copy`. A range policy on an access mark is a later question (the range is of the address the access touches; a
  range names `base`, which is a different place from the access's own).
- Checker rules: the fraction in (0.0, 1.0]; `primary_bytes <= total_bytes`; `total_bytes <= 4 GiB` (it is a `u32`
  operand, so the bound is the type's); a range's `base` a readable or writable element of a global buffer; the secondary
  limited to the two forms above. Each rule gets a test with the form that breaks it beside one that is admitted.
- Interpreter, serial C: ignore it, as for `L2Eviction` today; an NVIDIA emitter builds the policy register with the
  matching `createpolicy` form.

## Open questions for a ruling

1. One Breaking PR for all four statements and the mark, or the statements first and the mark later (the mark is `Copy`)?
2. The fraction as `f32` bits (proposed) or a rational?
3. A `Range` on the tensor-map copies only first, with the access mark taking `Priority` and `Fraction` only?
4. `createpolicy.range.fabric` and `.cvt`: out of scope here; confirm.

Rulings (2026-12-27): 1, one change for the four statements and the mark; 2, `f32` bits; 3, `Range` on the tensor-map copies
only; 4, both out of scope.
