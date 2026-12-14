kind: **BREAKING**: packed values wider than 128 bits
---
`Pack` and `BitcastPacked` of 8 or 16 lanes are admitted at any typed lane (`float32x16`, 512 bits), and the interpreter computes, loads and stores every wide packed value. An emitter whose language has no type of that shape must refuse it by name or write the lanes separately. A bitcast or an atomic still takes at most one 128-bit word. (Mojo 52)
