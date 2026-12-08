kind: converter: a `for` initializer runs once
---
A `for` that lifts to the constant or general loop form could run the loads and atomics of its initializer more than once; they now run once (oracle run with `atomicAdd`, ROADMAP U77).
