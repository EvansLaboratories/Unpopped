kind: `ScheduleHint::Interleave`, a hint to interleave a block's subgroups in phases
---
`ScheduleHint::Interleave { phases }` asks the target to run the block's subgroups in `phases` staggered phases, so one
waits on memory while another does arithmetic. Like every scheduling hint it changes no result and adds no
synchronisation; `phases` below 2 is refused. `ScheduleHint` is `non_exhaustive`, so this is additive. Verified in the
oracle (same bytes with and without the hint) and by the checker's refusals.
