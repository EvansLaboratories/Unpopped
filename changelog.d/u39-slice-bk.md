kind: refactor: smaller lift, checker and dependent-launch functions (U39 slice BK)
---
Four functions are split into smaller private ones: `lift_elementwise`, the kernel lift's contraction check, the call
argument check and the oracle's dependent launch. No behaviour change.
