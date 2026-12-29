kind: fix
---
A call with written template arguments to an overloaded function template runs the definition its arguments pick (U19). New `kernel_body_deduce_edges.rs` covers this and what a call without `<...>` deduces.
