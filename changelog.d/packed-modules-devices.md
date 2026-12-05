kind: `unpopped-cpu-c` spells packed locals in modules and in launches with `Device` barriers or several devices
---
`unpopped-cpu-c` now spells a packed local in a module function and in a launch with a `Device`, `Cluster` or `System`
barrier or several devices (ROADMAP U15, slice 2). A packed function result is declined by name, and so is a packed
atomic, the multicast one included. No patent search or read was done for it.
Test: `crates/unpopped-cpu-c/tests/kernel_packed_emit_agrees.rs`.
