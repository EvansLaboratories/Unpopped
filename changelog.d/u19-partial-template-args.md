kind: a template call with its last types deduced lifts
---
- `unpopped-convert`: a helper called with leading template arguments written and trailing `typename`s left to deduction (`dequantize_block<QK, QR, dequantize_q5_0>(vx, y, k)`) lifts. It still declines when the helper has an explicit specialisation, or names a deduced type inside `<...>` (U19).
