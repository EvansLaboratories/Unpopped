kind: refactor
---
Smaller kernel oracle and checks (U39 slice X): `tcgen05_scales` hands its stride, byte decode and B-duplication check to `scale_stride`, `decode_scale` and `check_b_duplicated`; `check_ld` hands its register, `.red` and `.compress` checks to `check_ld_side`. No behaviour change.
