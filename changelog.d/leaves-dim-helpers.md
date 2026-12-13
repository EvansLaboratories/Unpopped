kind: `DimExpr::ceil_div`, `floor_mod` and `min` builder helpers (CuTe 16)
---
- `DimExpr::ceil_div`, `DimExpr::floor_mod` and `DimExpr::min` build those operations from the existing `Sub`, `Mul` and `Div` nodes; no node, wire tag or key is added. A zero divisor and `i64::MIN / -1` decline as `Div` does.
