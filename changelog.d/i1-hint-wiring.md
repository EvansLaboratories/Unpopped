kind: Added
---
`Frontend::with_hint_target(target)` makes every lift of that frontend report the tuning its source states (`#pragma unroll N`, a vector width) in `Lifted::hints`, each tagged as observed for the target. The default is no target, so every existing lift is unchanged; hints are advisory and the op is identical with and without one. ROADMAP I1 is marked built.
