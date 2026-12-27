kind: refactor: smaller oracle pointer-set step (U39 slice BC)
---
The oracle pointer-set step takes one small method per pointer form that needs more than a line (byte view, entry pointer array, peer, kernel pointer array). Every trap and its text are unchanged.
