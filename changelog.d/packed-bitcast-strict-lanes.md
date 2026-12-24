kind: `BitcastPacked` to `F32Strict` lanes
---
`types::bitcast_lane` spells a `BitcastPacked` into `F32Strict` lanes, as it does into `F32` lanes, so `unpopped-cpu-c` and the
other lowerings that use it no longer decline that lane type (ROADMAP U15). Verified by the packed differential test against the
interpreter.
