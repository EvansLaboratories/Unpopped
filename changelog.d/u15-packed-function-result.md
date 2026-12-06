kind: a packed function result runs in cpu-c (U15)
---
`unpopped-cpu-c` declined a module function whose result local is packed (`local N is a packed function result`). It now
returns it through the same out-pointer as a scalar result, pointing to the array of lanes, copied whole at every
`Return` and into the caller's packed local, for `Call` and `CallTuple`, serial and in a launched module. Verified: the
compiled C writes the interpreter's bytes for a `Call` that returns 4 lanes, in a serial entry and with 2 threads; a
halved copy at the `Return` fails that test.
