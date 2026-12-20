# U90: an IR-level static `if` / `for`

Status: design note, no code. Row U90 (ROADMAP): "Evaluate the source's own compile-time constants, including the control flow they decide."

## What exists

- The lifter (`unpopped-convert`) evaluates the source's own constants where it lifts: an `if constexpr` over them lifts the taken arm only,
  a condition that calls a `constexpr` function of them is run on constants, and a loop with constant bounds lifts as an ordinary `Stmt::For`.
- A caller-supplied constant for a template parameter (`LiftContext::with_const`), a macro (`with_define`) or a scalar parameter
  (`with_param_value`) reaches the lifter before the lift, so the taken arm is decided there too.
- The IR already has `Stmt::If` and `Stmt::For`. A condition or bound that is a constant is an ordinary constant expression there: the oracle
  runs one arm, and an emitter prints both (the compiler of the target folds it).

## What "IR-level static" would add

Only a statement whose condition is a value the **caller binds after the kernel is built** (a specialisation constant), so that the kernel
stays one kernel and each launch or generate step picks its arm. For a constant known when the IR is built there is nothing to add: the
builder emits the arm it wants.

That needs a specialisation-constant leaf in `ScalarExpr` (exhaustive, so Breaking) and a rule for how the bound value reaches the key
(it can move KISS bytes, which a person decides first). Nothing in the corpus needs it: every census kernel whose value a caller states is served by the
lift-time bindings above. The row says to wait for a named kernel that needs the value to stay symbolic.

## Decision

Build nothing. When a named kernel needs a symbolic constant, the options note starts from: one new `ScalarExpr` leaf naming a constant of the
`Module`, a checker rule that both arms of a static `if` type-check, an oracle that takes the binding as an argument, and every emitter
declining the leaf by name until it lowers it.
