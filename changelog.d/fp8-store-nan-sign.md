kind: the C FP8 store helpers keep a NaN's sign
---
`unpopped::cfamily::fp8_helpers`: `unpopped_f8e4m3fn_store` and `unpopped_f8e5m2_store` return `0xFF` for a NaN with the sign
bit set and `0x7F` otherwise. `unpopped-cpu-c/tests/fp8_store_nan_sign.rs` compiles and runs both.
