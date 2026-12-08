kind: converter: loop bounds and reference parameters
---
Updated handling of counted-loop bounds and steps, and of reference parameters (ROADMAP U77). A `T&` parameter given a
scalar local whose address is taken now lifts.
