kind: Added
---
`unpopped-convert` lifts `__pipeline_memcpy_async(dst, src, 4|8|16)`, `__pipeline_commit()` and `__pipeline_wait_prior(N)` to
`CopyAsync`, `AsyncCommit` and `AsyncWait`; the zero-fill fourth argument declines by name.
