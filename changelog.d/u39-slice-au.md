kind: refactor: smaller kernel phase runner (U39 slice AU)
---
The oracle kernel phase runner builds its thread context, loads the thread's saved state and stores the context back in small named functions. Behaviour is unchanged.
