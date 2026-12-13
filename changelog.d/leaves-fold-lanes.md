kind: `ScalarExpr::fold_lanes`, a one-thread fold over the lanes of a packed value (Mojo 54)
---
- `ScalarExpr::fold_lanes(vector, lanes, combine)` folds `Extract(vector, i)` left to right, for a vector sum, maximum and the like. It builds existing nodes only.
