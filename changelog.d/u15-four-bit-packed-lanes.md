kind: packed `I4`/`U4` locals run in the launch interpreter and in cpu-c (U15)
---
A packed local of `I4` or `U4` lanes passed `check_kernel` but trapped `Unsupported` in the launch interpreter, and
`unpopped-cpu-c` declined it. Both now run it: a vector `Load` from a packed buffer (two elements to a byte, low nibble
first), a vector `Store` into and `Load` from a `Private` allocation, and a lane read through a widening `Cast`. The
checker is unchanged, so sub-byte lanes still take no `Pack` or arithmetic and no store outside `Private`. A
`BitcastPacked` to `I4`/`U4` lanes is still declined. Verified: the compiled C writes the interpreter's bytes for 2, 4, 8
and 16 lanes of both types.
