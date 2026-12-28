kind: fix
---
A call with written template arguments (`f<2>(x)`) to an overloaded function template now runs the definition its arguments pick (U19). One definition was instantiated whatever the arguments were, so the lift could silently run the wrong body. Conformance round 81: new `kernel_body_deduce_edges.rs` covers this and what a call without `<...>` deduces.
