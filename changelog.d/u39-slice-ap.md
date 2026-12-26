kind: refactor: smaller plan builder (U39 slice AP)
---
The plan builder derives each access kind's schedule in its own small function (reduction, window, row sort, im2col, elementwise) and assembles the plan in one place. Behaviour is unchanged.
