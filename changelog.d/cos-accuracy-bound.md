kind: **fix**: the accuracy bound of `approx` `Cos` is corrected
---
`numerics::COS_APPROX_ABS` is 2^-21.19 (it was 2^-21.41). For `__cosf` the CUDA Programming Guide lists 2^-21.41 (v13.5) and
2^-21.19 (v10.2 and earlier); the larger is used.
