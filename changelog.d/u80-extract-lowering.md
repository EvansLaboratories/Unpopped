kind: `Extract` of a lane-wise packed expression lowers to scalar code (U80)
---
- `lower_expr` and `lower_dag` now spell an `Extract` of a `Pack`, or of `Add`, `Sub`, `Mul`,
  `Fma`, `Min`, `Max`, `Select` or `Cast` over packed values, or of a `BitcastPacked`, as scalar code for that lane
  (ROADMAP U80). These declined before. A whole packed value and a packed
  local still decline, as does an emitter that declares no compute dtype.
- New `unpopped::types::bitcast_lane`: the lane slicing moved from `unpopped-cpu-c` into the core.
