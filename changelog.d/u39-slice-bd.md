kind: refactor: smaller oracle atomic step (U39 slice BD)
---
The oracle atomic read-modify-write hands its integer form and its flush-to-zero f32 add to named functions. Every trap and result is unchanged.
