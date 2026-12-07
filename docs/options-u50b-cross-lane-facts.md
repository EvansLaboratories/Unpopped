# Design note: cross-lane value facts, `max_contiguous` and `max_constancy` (ROADMAP U50b)

Status: **proposal; nothing is built.** Read at `origin/main` `68131f94`.

## The gap

`Stmt::Assume { cond }` (U50) is a fact one thread can state about its own values. `max_contiguous(x, n)` and `max_constancy(x, n)`
relate the values of **several** lanes: within each aligned group of `n`, `x(i + 1) == x(i) + 1`, or `x(i) == x(i0)`. No per-thread
condition says that.

## Proposal: a statement with no result, checked by the oracle

```text
Stmt::AssumeLanes { value: ScalarExpr, fact: LaneFact, group: u32, scope: Scope }
LaneFact::Contiguous | LaneFact::Constant
```

| Point | Rule |
|---|---|
| Lanes | ranked in `scope` (`Subgroup` or `Block`); groups are ranks `[k*group, (k+1)*group)`. A short last group is checked over the lanes it has |
| Values | integers only. `Contiguous` is exact: a step that wraps its type is a violation |
| `group` | a constant, at least 2. `group` larger than the scope is refused by the checker, as is `scope == Thread` |
| Oracle | every lane of the scope arrives, then each group is compared; a false fact is `KernelTrap::AssumptionViolated` |
| Control | uniform, as for a `Collective` (v1). A lane that stops short is the existing barrier-mismatch trap |
| Memory | **orders nothing.** The oracle's race detector must not take it as a happens-before edge: devices drop the statement, so an edge here would hide a real race |
| Results | none. No local is defined and no lane learns whether the fact held |
| Emitters | may use it as a hint, must not rely on it. `unpopped-cpu-c` ignores it, and it does not split a thread loop |

`Block` scope is there because a Triton block-level value is not tied to one warp. That mapping is the front end's to make; this note
has not verified Triton's own grouping rule against its docs, and the build must before a lift maps onto it.

### Why not a hint field on the value

A field (`LocalDecl { contiguous: n }`) has no point in the program at which "all lanes have their value" is true, so the oracle would
have to check at every assignment and still gather the lanes there. A statement says where.

### The cost

It is a rendezvous only to the checker and the oracle. So it constrains where a front end may write it (uniform control) although no
device waits. Allowing it under divergent control, checked over the lanes that arrive, can be added later without breaking a kernel.

## Not in this note

`tt.annotate` attaches named attributes to a value. It states no property the oracle could check, so it is not a lane fact. Proposed
as its own row (U50c) for the attributes that do change lowering.

## Build, once approved

1. The variant, serde, checker refusals (each with a mutant). **Breaking**: `Stmt` is exhaustive, so every walker gains an arm,
   including the `KernelEffects` walk now in progress on the mma lane.
2. Oracle check in the resumable evaluator, with violating and holding kernels for both facts, a short last group and a wrapping step.
3. cpu-c ignores it, with a compiled differential.

## Questions

| # | Question | Recommendation |
|---|---|---|
| Q1 | Statement or hint field | Statement |
| Q2 | `Subgroup` only, or `Block` too | Both |
| Q3 | Divergent control in v1 | No |
