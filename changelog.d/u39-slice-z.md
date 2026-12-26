kind: refactor
---
Smaller window plan code (U39 slice Z): the `Im2Col` oracle reads its geometry from an `Im2ColDims` value, and `validate_im2col` hands its operand and geometry assertions to `assert_im2col_operands` and `assert_im2col_geometry`. No behaviour change; the assertion messages are unchanged.
