kind: Changed
---
Smaller C-family walker functions (U39 slice J): `collect_groups` reads each case through `case_statements`; `vector_value` hands its derived and composed forms to `vector_value_derived` and `vector_value_composed`; the preprocessor `operand` reads `defined` through `defined`. A pure move; the lifted IR is unchanged.
