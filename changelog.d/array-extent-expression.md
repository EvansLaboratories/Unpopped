kind: a struct array field sized by arithmetic over file-scope constants lifts (`float data[ROWS][COLS + 1];`) (U19)
---
The extent of a struct array field may be integer arithmetic over literals and file-scope `constexpr` names, as a class template with named-constant arguments produces. A name that is not a constant integer declines by name. Checked on the oracle (`tests/kernel_body_array_extent_expr.rs`).
