kind: `unpopped-cpu-c` spells a `BitcastPacked`; the interpreter evaluates an integer lane of one
---
`unpopped-cpu-c` now spells a `BitcastPacked` of a 32- or 64-bit scalar to integer or `F32` lanes, bound to a packed
local, stored, or read a lane at a time, lane 0 least significant (ROADMAP U15, slice 2). Narrow-float lanes and a
`BitcastPacked` under a lane-wise operator are still declined. Fixed: the launch interpreter trapped `Unsupported` on an
integer lane of a `BitcastPacked`. No patent search or read was done for it.
Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`.
