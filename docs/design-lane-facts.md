# Design note: facts that relate the values of several lanes (ROADMAP U50b)

Status: **built**: `Stmt::LaneFact` and `LaneRelation` (the checker, the launch oracle, `unpopped-cpu-c` ignoring it; tests `kernel_lane_fact.rs`). Base: `origin/main` at the time of writing.

## The need

`Stmt::Assume` states a fact about one thread's values, and the oracle traps a false one. Triton's `max_contiguous(x, n)`
and `max_constancy(x, n)` relate the values of **several lanes**: within each aligned group of `n` lanes,
`x(lane + 1) == x(lane) + 1` (contiguous) or `x(lane + 1) == x(lane)` (constant). A per-thread condition cannot say
that, because no one thread sees the other lanes' values.

## Two shapes

- **H, a hint field** on a value (a `Place` or an access), described and not checked. It costs nothing to write and
  nothing to get wrong, and it is never tested, so a front end's mistake ships silently.
- **C, a fact statement** with no result: every lane of a subgroup states the fact together, and the oracle, which sees every
  lane's value at a subgroup rendezvous as it does for a `Collective`, traps when it is false. Nothing is returned to
  any lane and no lane can branch on the check.

A third shape, **R**, a collective that returns the check's Boolean to the lanes, is not proposed. It is a new
collective with a result, and nothing in the union rows asks for one.

## Recommendation

Build **C**, and let a front end that has only a hint use it with the check switched off by the oracle's own flag for
facts. The reasons: the existing `Assume` is already trap-checked ("testable"), so a fact the oracle cannot check would
be the odd one out; and one statement serves both rows (`max_contiguous` and `max_constancy`) with a field for the
relation.

Sketch, not a signature:

    Stmt::LaneFact { value: ScalarExpr, group: u32, relation: LaneRelation }
    enum LaneRelation { Contiguous, Constant }

- `group` is a power of two that divides the subgroup size; the groups are the aligned runs of `group` lanes.
- The statement is reached in uniform control by the whole subgroup (a divergent one is `BarrierDivergent`, as for a
  collective). It reads no memory, writes none, defines no local and orders nothing.
- A lane that has returned or is inactive makes the fact unevaluable for its group: the oracle skips that group and says
  so in the trap text, not a pass.
- The trap is `KernelTrap::AssumptionViolated`, reused, with the group's first lane in the report.

## What emitters may do

Emit nothing, or spell the target's own assumption or annotation where the target has one. **An emitter does not use
the fact to change how code is generated** (no turning the group's base into a uniform value, no replacing the access
with a wider one, no lowering the check to a vote). Any such use is a separate decision with its own review, and this
note does not make it. `unpopped-cpu-c` ignores the statement, as it ignores `Assume`.

## Tests when it is built

A group that holds passes and a group that fails traps; the control is the same kernel with one lane perturbed. Both
relations; `group` equal to the subgroup size and smaller than it; a non-aligned group is refused by the checker; a
divergent reach is refused; a mutation that compares the wrong neighbour is caught.

## Open

Whether `value` should allow a `Private` allocation element (a vector of registers) as well as a scalar. The union row
asks for the scalar form only.
