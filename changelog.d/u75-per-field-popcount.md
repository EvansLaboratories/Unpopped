kind: feat: the per-field vector popcount, `Popc` of a packed value (ROADMAP U75)
---
`UnaryOp::Popc` on a packed value counts each lane at the lane's own width and returns a packed value of the same lane type; the oracle runs it (`tests/kernel_popc_lanes.rs`, checked against a per-bit loop at 8 and 16 bits). cpu-c declines it by name. The count-then-compare lowering and a vector `Clz` stay held; the source guard on `UnaryOp::Clz` says so.
