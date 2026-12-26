kind: refactor: smaller kernel argument binding (U39 slice AV)
---
The oracle kernel argument binder takes one small function per parameter kind (specialization constant, struct fields, pointer array, scalar). Every refusal and its text are unchanged.
