kind: converter: loop bounds read through another name, and references to address-taken locals
---
A `const T&` parameter bound to a scalar local whose address is taken now reads that local; before, it held a copy made at
the call, so a store through a pointer was not seen (the same for a `const T&` bound to a vector lane, `v.x`) (a `T&` parameter given such a local declined, and now lifts). A counted
`for` whose bound or step reads one reference parameter while the loop writes through another naming the same object now
declines (ROADMAP U77); before, the bound was read once.
