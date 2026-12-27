kind: refactor: smaller coordinate plan check (U39 slice BL)
---
The coordinate plan check hands its Coord and CoordInt leaves to named functions. The walk over the expression stays whole, and every refusal and its text is unchanged.
