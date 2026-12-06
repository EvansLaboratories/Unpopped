kind: `BitcastPacked` to 4-bit and 16-bit float lanes in cpu-c (U15)
---
`check_packed_bitcast` now takes `I4`/`U4` as a lane type (new `types::lane_bits`: 4 for the sub-byte integers,
otherwise `typed_bits`), so a 2-, 4-, 8- or 16-lane nibble view of an 8- to 64-bit word type-checks and the oracle
evaluates it (lane 0 the least significant nibble). `unpopped-cpu-c` spells a `BitcastPacked` to `I4`, `U4`, `F16` and
`Bf16` lanes, from an operand of 8 to 64 bits, and a `Bitcast` between a 16-bit integer and `F16`/`Bf16` (the pattern
itself). Verified: the compiled C writes the interpreter's bytes for every case; a lane-shift mutation turns both tests red.
