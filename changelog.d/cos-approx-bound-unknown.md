kind: **BREAKING**: an approximate cosine's bound is now reported as unknown
---
`contract::ulp_bound` and `ulp_bound_measured_for` report an unknown bound (`f64::INFINITY`, the answer a non-CUDA target already gets) for a body holding an approximate cosine (`Qualified(Cos)` with `approx` set). `precision_of` therefore reports `("approximate", None)` and `oracle::required_fidelity` returns `None`. The plain cosine (2 ulps) and every other rating are unchanged. Test: `approx_cos_bound_unknown.rs`.
