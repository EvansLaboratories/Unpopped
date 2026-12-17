kind: test: conformance round 11 (mutation pass over the pointer-to-struct local, #856)
---
Conformance round 11: a pointer-to-struct local (#856) is tested with 2-byte and 1-byte members, a 6-byte element, a subtracted offset, a cast over another layout's bytes and a lambda inside a loop; 15 seeded mutants of the local's lift, 14 killed, 1 equivalent (a range-for loop is declined before the declaration is reached).
