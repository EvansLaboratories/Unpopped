kind: add `RECOGNIZERS`, the list of idiom rules `read_hints` applies (I4 census)
---
`unpopped-convert` now exports `RECOGNIZERS` and `Recognizer`: each rule `read_hints` applies (`#pragma unroll N`, vector type width), with a source fixture and the hint kinds it must give. A test reads every fixture twice and requires the same hints and spans, and that the list covers every kind the reader emits. This is a census of what the reader recognizes, not a round trip: no emitter in this tree prints hints. Additive. Verified by the new `hints` tests.
