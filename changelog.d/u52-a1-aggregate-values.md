kind: **BREAKING**: `ScalarExpr::Aggregate` and `ScalarExpr::Field`, aggregate-valued expressions (ROADMAP U52, A1)
---
`ScalarExpr` is exhaustive, so every `match` on it gains two arms. `Aggregate(fields)` is a struct, optional or enum value
and `Field(value, i)` reads field `i`, through nested aggregates and through a `Select` of two aggregates.
`KernelFn::resolve_aggregates` rewrites a field to the expression it names, so the checker, the oracle and `unpopped-cpu-c`
see scalar expressions; an emitter calls it before reading statements (`Module::hoist_extern_pure` already does).
`KernelFn::group_value` reads a `LocalGroup` as such a value. New `TypeError::AggregateValue` refuses a bare aggregate, a
field past the end or of a non-aggregate, and an aggregate in a position the rewrite does not cover (it covers a `Let`,
`Assign`, `Store` or `MaskedStore` value, an `If` condition and by-value call arguments). Only the field read is typed and
evaluated. There is no aggregate local, whole-aggregate assignment or memory layout: an aggregate is held as a group and is
stored or loaded field by field.
