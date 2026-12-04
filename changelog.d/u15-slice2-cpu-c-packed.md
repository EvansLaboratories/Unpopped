kind: `unpopped-cpu-c` spells packed locals and vector accesses (U15 slice 2); lane-wise operators over packed locals evaluate
---
`unpopped-cpu-c` spells a packed local as a small C array and a vector `Load` or `Store` as one `memcpy` of `lanes`
consecutive elements, in serial and launched kernels (ROADMAP U15). An unaligned vector access returns status `4`; one
past the allocation, or past the reach of a buffer's view (the C ABI carries no storage length), returns `1`. It declines
by name narrow-float and sub-byte lanes, `BitcastPacked`, packed locals in a module or in a launch with `Device`
barriers, peer places or several devices, and vector accesses of laid-out allocations. The launch interpreter now
evaluates a lane-wise operator over packed **locals** (it trapped `a packed expression with no lane form`).
`unpopped::types::map_children` is public. Verified against the interpreter by compiling and running the C
(`tests/kernel_packed_emit_agrees.rs`).
